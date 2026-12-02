"""Owner-side CPU publication of refinement on an existing 5 cm world grid."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from math import prod
from operator import index

import numpy as np


@dataclass(frozen=True, slots=True)
class Ticket:
    session: str
    pose_version: int
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]
    task_id: int
    started_ns: int


@dataclass(frozen=True, slots=True)
class _Voxel:
    probability: np.ndarray
    instance_id: int
    instance_class: int
    expected_raw_instance_id: int = 0


@dataclass(frozen=True, slots=True)
class _ConsensusVoxel(_Voxel):
    task_id: int = 0
    captured_ns: int = 0
    label: int = -1
    repeated: bool = False


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError('Expected an integer, not a boolean')
    return index(value)


def _triple(values):
    result = tuple(map(_integer, values))
    if len(result) != 3 or any(not -(2**63) <= item < 2**63 for item in result):
        raise ValueError('Expected three int64 world coordinates')
    return result


def _key_array(values, limit=None):
    array = np.asarray(values)
    if array.dtype != np.int64 or array.ndim != 2 or array.shape[1] != 3:
        raise ValueError('Expected Nx3 int64 world voxel keys')
    if limit is not None and len(array) > limit:
        raise ValueError('Voxel list exceeds the refinement bound')
    return array


def _keys(values, limit=None):
    return list(map(tuple, _key_array(values, limit).tolist()))


def _inside(key, ticket):
    return all(lo <= value < hi for value, lo, hi in zip(key, ticket.lower, ticket.upper))


def _mask(values, n, name):
    values = np.asarray(values)
    if values.shape != (n,) or values.dtype != np.bool_:
        raise ValueError(f'{name} must be a length-N bool array')
    return values


def _ids(values, n):
    values = np.asarray(values)
    if values.shape != (n,) or values.dtype != np.int64 or (values < 0).any():
        raise ValueError('Instance IDs must be nonnegative int64 values aligned with voxel keys')
    return values


def _surface(arrays, n):
    occupancy = np.asarray(arrays['occupancy_state'])
    if occupancy.shape != (n,) or not np.isin(occupancy, (0, 1, 2)).all():
        raise ValueError('Expected aligned unknown/free/occupied occupancy state')
    occupied = occupancy == 2
    if 'geometry_known' in arrays:
        occupied &= _mask(arrays['geometry_known'], n, 'geometry_known')
    if 'fine_surface' in arrays:
        occupied &= _mask(arrays['fine_surface'], n, 'fine_surface')
    return occupied


def _native_label_adjacent(key, label, native_labels):
    x, y, z = key
    return any(native_labels.get(neighbor) == label for neighbor in
               ((x - 1, y, z), (x + 1, y, z), (x, y - 1, z),
                (x, y + 1, z), (x, y, z - 1), (x, y, z + 1)))


class LocalOverlay:
    """One latest pending ticket, with commits and invalidation on the map owner.

    Call invalidate with cleared/reset keys after every native commit, before
    applying an asynchronous result. Live occupancy and optional explicit fine
    surface evidence must describe the same world grid at apply time. The owner
    calls set_context immediately on session or pose-coordinate change.
    """

    def __init__(self, max_roi_voxels=262_144, max_age_ns=5_000_000_000, max_overlay_voxels=262_144,
                 *, overwrite_conflicting_ids=False, correct_weak_semantics=False, extend_stable_matches=False,
                 require_neighbor_semantic_support=False):
        self.max_roi_voxels, self.max_age_ns, self.max_overlay_voxels = map(_integer,
            (max_roi_voxels, max_age_ns, max_overlay_voxels))
        if min(self.max_roi_voxels, self.max_age_ns, self.max_overlay_voxels) < 1:
            raise ValueError('Expected positive overlay bounds and maximum age')
        self.overwrite_conflicting_ids = bool(overwrite_conflicting_ids)
        self.correct_weak_semantics = bool(correct_weak_semantics)
        self.extend_stable_matches = bool(extend_stable_matches)
        self.require_neighbor_semantic_support = bool(require_neighbor_semantic_support)
        self._context = None
        self._next_task_id = 1
        self._ticket = None
        self._invalidated = set()
        self._entries = OrderedDict()
        self._mesh_surface = None

    def set_context(self, session, pose_version):
        pose_version = _integer(pose_version)
        if not isinstance(session, str) or not session or pose_version < 0:
            raise ValueError('Expected a session and a nonnegative pose version')
        context = session, pose_version
        if context == self._context:
            return
        if self._context is not None and session == self._context[0] and pose_version < self._context[1]:
            raise ValueError('Pose version cannot go backward within a session')
        self._context = context
        self._ticket = None
        self._invalidated.clear()
        self._entries.clear()
        self._mesh_surface = None

    def begin(self, *, session, pose_version, lower, upper, started_ns):
        lower, upper = _triple(lower), _triple(upper)
        lengths = [hi - lo for lo, hi in zip(lower, upper)]
        started_ns = _integer(started_ns)
        if min(lengths) < 1 or prod(lengths) > self.max_roi_voxels or started_ns < 0:
            raise ValueError('Core ROI or start time is outside the overlay bounds')
        self.set_context(session, pose_version)
        ticket = Ticket(session, _integer(pose_version), lower, upper, self._next_task_id, started_ns)
        self._next_task_id += 1
        self._ticket = ticket
        self._invalidated.clear()
        return ticket

    def invalidate(self, voxel_keys):
        """Remove prior refinements and reject matching keys from the in-flight job."""
        for key in _keys(voxel_keys):
            self._entries.pop(key, None)
            if self._ticket is not None and _inside(key, self._ticket):
                self._invalidated.add(key)
            if self._mesh_surface is not None:
                ticket, occupied = self._mesh_surface
                if _inside(key, ticket):
                    occupied[tuple(value - lower for value, lower in zip(key, ticket.lower))] = False

    def publish_mesh_surface(self, ticket, keys, now_ns):
        """Replace the bounded mesh hint while its separate label job is still running."""
        if ticket is None or ticket != self._ticket or not 0 <= now_ns - ticket.started_ns <= self.max_age_ns:
            return None
        keys = np.asarray(keys)
        if keys.dtype != np.int64 or keys.ndim != 2 or keys.shape[1] != 3:
            raise ValueError('Expected Nx3 int64 mesh surface keys')
        lower, upper = np.asarray(ticket.lower), np.asarray(ticket.upper)
        inside = ((keys >= lower) & (keys < upper)).all(axis=1)
        occupied = np.zeros(tuple(upper - lower), dtype=bool)
        occupied[tuple((keys[inside] - lower).T)] = True
        if self._invalidated:
            invalidated = np.array(sorted(self._invalidated), dtype=np.int64) - lower
            occupied[tuple(invalidated.T)] = False
        self._mesh_surface = ticket, occupied
        return int(occupied.sum())

    def mesh_occupancy_rows(self, keys, candidates, now_ns):
        if self._mesh_surface is None:
            return None
        ticket, occupied = self._mesh_surface
        if now_ns - ticket.started_ns > self.max_age_ns:
            self._mesh_surface = None
            return None
        lower, upper = np.asarray(ticket.lower), np.asarray(ticket.upper)
        rows = np.flatnonzero(candidates)
        indices = keys[rows]
        inside = ((indices >= lower) & (indices < upper)).all(axis=1)
        selected = rows[inside][occupied[tuple((indices[inside] - lower).T)]]
        promoted = np.zeros(len(keys), dtype=bool)
        promoted[selected] = True
        return promoted

    def apply(self, ticket, proposal, live, *, now_ns, proposed_classes, live_classes):
        """Commit a same-grid patch. Class dictionaries use ScanNet20 IDs 1..20."""
        if ticket is None or ticket != self._ticket:
            return {'status': 'stale_ticket'}
        age_ns = _integer(now_ns) - ticket.started_ns
        if not 0 <= age_ns <= self.max_age_ns:
            self._ticket = None
            self._invalidated.clear()
            return {'status': 'expired', 'age_ns': age_ns}

        proposed = _keys(proposal['voxel_indices'], self.max_roi_voxels)
        current = _keys(live['voxel_indices'], self.max_roi_voxels)
        n = len(proposed)
        if len(set(proposed)) != n or len(set(current)) != len(current):
            raise ValueError('Expected unique proposal and live voxels')
        probabilities = np.asarray(proposal['semantic_probability'])
        semantic_known = _mask(proposal.get('semantic_known', np.ones(n, dtype=bool)), n, 'semantic_known')
        if probabilities.shape != (n, 20) or probabilities.dtype != np.float32:
            raise ValueError('Expected aligned float32 probabilities for 20 classes')
        known_probabilities = probabilities[semantic_known]
        if (not np.isfinite(known_probabilities).all() or (known_probabilities < 0).any() or
                not np.allclose(known_probabilities.sum(axis=1), 1., rtol=0, atol=2e-6)):
            raise ValueError('Known candidate probabilities must be finite, normalized and nonnegative')
        proposed_ids = _ids(proposal['instance_id'], n)
        live_ids = _ids(live['instance_id'], len(current))
        viable_surface = _surface(live, len(current))
        current_rows = {key: row for row, key in enumerate(current) if viable_surface[row]}
        if any(not 3 <= proposed_classes.get(int(identifier), 0) <= 20 for identifier in np.unique(proposed_ids[proposed_ids > 0])):
            raise ValueError('Every positive proposed instance needs a ScanNet20 object class')

        pairs = Counter()
        proposed_sizes = Counter()
        live_sizes = Counter()
        raw_pairs = Counter() if self.extend_stable_matches else None
        raw_sizes = Counter() if self.extend_stable_matches else None
        eligible = []
        for row, key in enumerate(proposed):
            if (key in self._invalidated or key not in current_rows or not _inside(key, ticket)
                    or not semantic_known[row]):
                continue
            local_id = int(proposed_ids[row])
            raw_id = int(live_ids[current_rows[key]])
            previous = self._entries.get(key)
            prior_id = previous.instance_id if previous and previous.expected_raw_instance_id == 0 else 0
            current_id = raw_id or prior_id
            current_class = live_classes.get(current_id)
            if current_class is None and raw_id == 0 and previous is not None:
                current_class = previous.instance_class
            if local_id:
                proposed_sizes[local_id] += 1
            if current_id:
                live_sizes[current_id] += 1
            if local_id and current_id and proposed_classes[local_id] == current_class:
                pairs[local_id, current_id] += 1
            if raw_pairs is not None and raw_id and raw_id in live_classes:
                raw_sizes[raw_id] += 1
                if local_id and proposed_classes[local_id] == live_classes[raw_id]:
                    raw_pairs[local_id, raw_id] += 1
            eligible.append((row, key, local_id, raw_id, prior_id))

        matches = {local_id: current_id for (local_id, current_id), overlap in pairs.items()
            if 3 * overlap > proposed_sizes[local_id] + live_sizes[current_id]}
        if len(set(matches.values())) != len(matches):
            raise AssertionError('Strict IoU > .5 must yield one-to-one matches on disjoint masks')
        guarded_matches = {}
        if raw_pairs:
            from stable_instance_guard import extend_stable_matches

            extended = extend_stable_matches(matches, raw_pairs, proposed_sizes, raw_sizes)
            guarded_matches = {local_id: identifier for local_id, identifier in extended.items() if local_id not in matches}

        proposals = {}
        filled_ids = 0
        guarded_filled_ids = 0
        overwritten_ids = 0
        consensus_count = 0
        labels = probabilities.argmax(axis=1) if self.correct_weak_semantics else None
        for row, key, local_id, raw_id, prior_id in eligible:
            target_id = matches.get(local_id, 0)
            if not raw_id and not target_id:
                target_id = guarded_matches.get(local_id, 0)
            stable_id = target_id
            expected_raw_id = 0
            if raw_id and stable_id != raw_id:
                target_class = proposed_classes.get(local_id)
                if (self.overwrite_conflicting_ids and stable_id and
                        live_classes.get(raw_id) == live_classes.get(stable_id) == target_class):
                    expected_raw_id = raw_id
                    overwritten_ids += 1
                else:
                    stable_id = 0
            elif not raw_id and not stable_id:
                stable_id = prior_id
            if stable_id and not raw_id and stable_id != prior_id:
                filled_ids += 1
                guarded_filled_ids += local_id in guarded_matches
            previous = self._entries.get(key)
            stable_class = (proposed_classes[local_id] if stable_id and target_id == stable_id else
                            previous.instance_class if stable_id and previous else 0)
            values = probabilities[row].copy()
            if labels is None:
                proposals[key] = _Voxel(values, stable_id, stable_class, expected_raw_id)
            else:
                label = int(labels[row])
                repeated = (values[label] >= .80 and isinstance(previous, _ConsensusVoxel) and
                            previous.label == label and previous.probability[label] >= .80 and
                            previous.task_id == ticket.task_id - 1 and
                            0 <= ticket.started_ns - previous.captured_ns <= self.max_age_ns)
                consensus_count += int(repeated)
                proposals[key] = _ConsensusVoxel(values, stable_id, stable_class, expected_raw_id,
                                                 ticket.task_id, ticket.started_ns, label, repeated)

        self._ticket = None
        self._invalidated.clear()
        for key, value in proposals.items():
            self._entries[key] = value
            self._entries.move_to_end(key)
        evicted = max(0, len(self._entries) - self.max_overlay_voxels)
        for _ in range(evicted):
            self._entries.popitem(last=False)
        report = {'status': 'committed', 'age_ns': age_ns, 'semantic_voxels': len(proposals),
                  'aligned_instances': matches, 'filled_instance_voxels': filled_ids,
                  'stored_voxels': len(self._entries), 'evicted_voxels': evicted}
        if self.overwrite_conflicting_ids:
            report['overwritten_instance_voxels'] = overwritten_ids
        if self.extend_stable_matches:
            report['guarded_instance_matches'] = guarded_matches
            report['guarded_filled_instance_voxels'] = guarded_filled_ids
        if self.correct_weak_semantics:
            report['repeated_semantic_voxels'] = consensus_count
        return report

    def overlay_query(self, arrays, *, fill_unknown=False, allow_correction=True):
        """Retain native geometry and weights, copying only modified label fields."""
        if not self._entries:
            return arrays
        keys = _key_array(arrays['voxel_indices'])
        surface = _surface(arrays, len(keys))
        native_ids = _ids(arrays['instance_id'], len(keys))
        semantic_elements = []
        id_elements = []
        surface_rows = np.flatnonzero(surface)
        for row, key in zip(surface_rows, _keys(keys[surface_rows])):
            entry = self._entries.get(key)
            if entry is None:
                continue
            known = arrays['semantic_known'][row]
            if fill_unknown:
                publish_semantics = not known and float(entry.probability.max()) >= .65
                if (self.correct_weak_semantics and allow_correction and known and
                        not native_ids[row] and not entry.instance_id and entry.repeated):
                    native_label = int(arrays['semantic_label'][row])
                    if 0 <= native_label < 20 and native_label != entry.label:
                        probabilities = arrays['semantic_probability'][row]
                        runner_up = max(probabilities[:native_label].max(initial=0.),
                                        probabilities[native_label+1:].max(initial=0.))
                        publish_semantics = probabilities[native_label] - runner_up <= .15
            else:
                publish_semantics = not known or not np.array_equal(entry.probability, arrays['semantic_probability'][row])
            if publish_semantics:
                semantic_elements.append((row, entry.probability))
            if entry.instance_id and native_ids[row] == entry.expected_raw_instance_id:
                id_elements.append((row, entry.instance_id))

        if self.require_neighbor_semantic_support and semantic_elements:
            known = arrays['semantic_known']
            labels = arrays['semantic_label']
            known_rows = np.flatnonzero(known)
            native_labels = dict(zip(_keys(keys[known_rows]), labels[known_rows]))
            semantic_elements = [(row, values) for row, values in semantic_elements
                                 if known[row] or _native_label_adjacent(tuple(keys[row].tolist()),
                                                                         values.argmax(), native_labels)]

        if not semantic_elements and not id_elements:
            return arrays
        result = dict(arrays)
        changed = []
        if semantic_elements:
            rows, values = zip(*semantic_elements)
            rows, values = list(rows), np.stack(values)
            result['semantic_probability'] = arrays['semantic_probability'].copy()
            result['semantic_known'] = arrays['semantic_known'].copy()
            result['semantic_label'] = arrays['semantic_label'].copy()
            result['semantic_probability'][rows] = values
            result['semantic_known'][rows] = True
            result['semantic_label'][rows] = values.argmax(axis=1)
            changed.extend(('semantic_probability', 'semantic_known', 'semantic_label'))
        if id_elements:
            rows, values = zip(*id_elements)
            result['instance_id'] = native_ids.copy()
            result['instance_id'][list(rows)] = values
            changed.append('instance_id')
        for name in changed:
            result[name].setflags(write=False)
        return result
