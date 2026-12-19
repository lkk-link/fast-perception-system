"""Sparse GPU instance evidence, stable IDs and conservative lost-object recovery.

Geometry owns visibility/clearing. A missing detection is never free-space
evidence. Only small per-object descriptors and sampled surfaces leave the GPU;
the full candidate map is copied to CPU only for explicit export/checkpoint.
"""
import argparse
import json
import math

import numpy as np
import torch

from instance_conflicts import publishable, resolve_competition, transfer_votes
from panoptic_output import promote_if_supported
from fragment_links import observe as observe_fragments


def _unit(value):
    value = np.asarray(value, np.float32)
    if value.ndim != 1 or not len(value) or not np.isfinite(value).all():
        raise ValueError('Appearance descriptor must be a finite nonempty vector')
    length = float(np.linalg.norm(value))
    return value / length if length > 1e-8 else None


def _shape_match(source, target, threshold):
    """Bounded rigid ICP with centroid initialization; returns symmetric support.

    ponytail: at most128 points/object, NumPy SVD avoids adding an ICP dependency.
    Large rotations or radically different partial views may remain unassociated.
    """
    a, b = np.asarray(source, np.float64), np.asarray(target, np.float64)
    if min(len(a), len(b)) < 12:
        return math.inf, 0.
    moved = a-a.mean(0)+b.mean(0)
    for _ in range(8):
        distance = ((moved[:, None]-b[None])**2).sum(2)
        matched = b[distance.argmin(1)]
        ca, cb = moved.mean(0), matched.mean(0)
        u, _, vt = np.linalg.svd((moved-ca).T @ (matched-cb))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1; rotation = vt.T @ u.T
        moved = (moved-ca) @ rotation.T+cb
    distance = np.sqrt(((moved[:, None]-b[None])**2).sum(2))
    left, right = distance.min(1), distance.min(0)
    # Both directions prevent a tiny partial patch from matching any large item.
    support = min(float((left <= threshold).mean()), float((right <= threshold).mean()))
    rmse = float(np.sqrt(np.mean(np.concatenate((left, right))**2)))
    return rmse, support


class OnlineInstances:
    def __init__(self, semantic_state, config=None, *, measured_shape=False, bounded_reid=False):
        self.semantic_state, self.device = semantic_state, semantic_state.device
        self.measured_shape = bool(measured_shape)
        self.bounded_reid = bool(bounded_reid)
        self.config = dict(min_voxels=12, confirm_observations=3,
            reid_confirm_observations=2,
            direct_min_probability=.15, direct_margin=.08,
            appearance_veto=.35, reid_similarity=.90, reid_margin=.06,
            shape_threshold_m=.075, shape_min_support=.8, max_shape_points=128,
            max_reid_candidates=8, evidence_rescale_at=4096.,
            reid_cache_frames=4, reid_cache_size=128)
        self.config.update(config or {})
        if set(self.config) != {'min_voxels', 'confirm_observations', 'reid_confirm_observations', 'direct_min_probability',
                'direct_margin', 'appearance_veto', 'reid_similarity', 'reid_margin',
                'shape_threshold_m', 'shape_min_support', 'max_shape_points',
                'max_reid_candidates', 'evidence_rescale_at', 'reid_cache_frames', 'reid_cache_size'}:
            raise ValueError('Unknown instance configuration')
        if any(not math.isfinite(float(x)) or x <= 0 for x in self.config.values()):
            raise ValueError('Instance parameters must be finite and positive')
        for name in ['min_voxels', 'confirm_observations', 'reid_confirm_observations', 'max_shape_points',
                     'max_reid_candidates', 'reid_cache_frames', 'reid_cache_size']:
            if isinstance(self.config[name], bool) or int(self.config[name]) != self.config[name]:
                raise ValueError('Instance count parameters must be integers: '+name)
        self.candidate_ids = torch.zeros((0, 3), dtype=torch.int64, device=self.device)
        self.candidate_counts = torch.zeros((0, 3), dtype=torch.float32, device=self.device)
        self.other_count = torch.zeros(0, dtype=torch.float32, device=self.device)
        self.objects, self.next_id = {}, 1
        self._step, self.pending_reidentifications = 0, {}
        # IDs are monotonic labels, never array offsets. Count all three
        # candidates, including runners-up that may later become the winner.
        self._support = {}
        self._missing_steps = {}
        self._vote_weights = None
        self._last_timestamp_ns, self._last_frame_id = None, None
        self._grow()

    def _grow(self):
        required = self.semantic_state.capacity_blocks*512
        if required <= len(self.other_count): return
        for name, dtype, width in [('candidate_ids', torch.int64, 3),
                                   ('candidate_counts', torch.float32, 3),
                                   ('other_count', torch.float32, 1)]:
            old = getattr(self, name)
            value = torch.zeros((required, width) if width > 1 else (required,),
                                dtype=dtype, device=self.device)
            value[:len(old)] = old; setattr(self, name, value)

    def _support_delta(self, before, after):
        if before.shape == after.shape:
            changed = before != after
            before, after = before[changed], after[changed]
        # Eviction and checkpoint loading can include many empty blocks. Do
        # not sort their empty candidate slots as if zero were an identity.
        old, new = before[before > 0], after[after > 0]
        if not (old.numel() or new.numel()):
            return
        ids, inverse = torch.unique(torch.cat((old, new)), return_inverse=True)
        signs = torch.ones_like(inverse)
        signs[:len(old)] = -1
        delta = torch.zeros_like(ids).scatter_add_(0, inverse, signs)
        for identifier, change in torch.stack((ids, delta), 1).tolist():
            if not change:
                continue
            n = self._support.get(identifier, 0) + change
            if n < 0:
                raise RuntimeError('Inconsistent instance support')
            if n:
                self._support[identifier] = n
            else:
                del self._support[identifier]

    def _prune_missing(self, timestamp_ns):
        """Track lost support in both modes. Full maps retain IDs for later recovery."""
        for identifier, obj in self.objects.items():
            if identifier in self._support:
                self._missing_steps.pop(identifier, None)
            elif identifier not in self._missing_steps:
                self._missing_steps[identifier] = self._step
                obj['status'] = 'missing'
                if obj['missing_since_ns'] is None:
                    obj['missing_since_ns'] = timestamp_ns
        if not self.bounded_reid:
            return
        pending = self.pending_reidentifications
        # Count the frame on which support vanished. A pending second
        # observation can complete just beyond that window.
        recent = [i for i, step in self._missing_steps.items()
                  if self._step - step < self.config['reid_cache_frames'] or i in pending]
        recent.sort(key=lambda i: (i in pending, self._missing_steps[i], i), reverse=True)
        for i in self._missing_steps.keys() - set(recent[:int(self.config['reid_cache_size'])]):
            del self.objects[i], self._missing_steps[i]
            pending.pop(i, None)

    def published_ids(self, winners):
        stable = sorted(i for i, obj in self.objects.items()
                        if publishable(self, i, obj))
        if not stable:
            return torch.zeros_like(winners)
        ids = torch.tensor(stable, dtype=torch.int64, device=self.device)
        index = torch.searchsorted(ids, winners).clamp_max_(len(ids)-1)
        return torch.where(ids[index] == winners, winners, 0)

    def _clear(self, keys):
        ids, known = self.semantic_state.addresses(keys)
        ids = ids[known]
        previous = self.candidate_ids[ids].clone()
        self._support_delta(previous, previous[:0])
        self.candidate_ids[ids] = 0; self.candidate_counts[ids] = 0; self.other_count[ids] = 0

    def _write(self, slots, global_ids):
        before = self.candidate_ids[slots].clone()
        labels, counts, other = before.clone(), self.candidate_counts[slots].clone(), self.other_count[slots].clone()
        same = labels == global_ids[:, None]
        existing = same.any(1)
        empty = labels == 0
        column = torch.where(existing, same.long().argmax(1),
                             torch.where(empty.any(1), empty.long().argmax(1), counts.argmin(1)))
        row = torch.arange(len(slots), device=self.device)
        replace = ~existing & ~empty.any(1)
        other[replace] += counts[row[replace], column[replace]]
        counts[row[~existing], column[~existing]] = 0
        labels[row, column] = global_ids
        if self._vote_weights is None:
            counts[row, column] += 1
        else:
            ordered_slots, weights = self._vote_weights
            counts[row, column] += weights[torch.searchsorted(ordered_slots, slots)]
        rescale = counts.sum(1)+other > self.config['evidence_rescale_at']
        counts[rescale] *= .5; other[rescale] *= .5
        self.candidate_ids[slots], self.candidate_counts[slots], self.other_count[slots] = labels, counts, other
        self._support_delta(before, labels)
        return rescale

    def _sample(self, points):
        unique = torch.unique(torch.round(points*1000).to(torch.int64), dim=0).float()/1000
        limit = int(self.config['max_shape_points'])
        if len(unique) > limit:
            unique = unique[torch.linspace(0, len(unique)-1, limit, device=self.device).long()]
        return unique.cpu().numpy()

    def _measured_points(self, frame, mask, local_id, depth, reliable, K, pose):
        # Identity uses actual current observations, not the map's first small fragment.
        import torch.nn.functional as F
        interior = F.avg_pool2d((mask == local_id).float()[None, None], 3, 1, 1)[0, 0] > .999
        pixels = torch.nonzero(interior & reliable, as_tuple=False)
        limit = int(self.config['max_shape_points'])*4
        if len(pixels) > limit:
            pixels = pixels[torch.linspace(0, len(pixels)-1, limit, device=self.device).long()]
        y, x = pixels[:, 0], pixels[:, 1]
        z = depth[y, x]
        points = torch.stack(((x+.5-K[0, 2])/K[0, 0]*z,
                              (y+.5-K[1, 2])/K[1, 1]*z, z), 1)
        return self._sample(points @ pose[:3, :3].T+pose[:3, 3])

    def _old_location_free(self, frame, points):
        """Candidate retrieval only; destructive clear still comes from geometry."""
        if not len(points): return False
        camera = (np.asarray(points)-frame.T_map_camera[:3, 3]) @ frame.T_map_camera[:3, :3]
        z = camera[:, 2]
        uv = camera[:, :2]/np.maximum(z[:, None], 1e-6)*np.diag(frame.K)[:2]+frame.K[:2, 2]
        xy = np.floor(uv).astype(np.int64); h, w = frame.depth_m.shape
        inside = (z > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        if int(inside.sum()) < self.config['min_voxels']: return False
        x, y, z = xy[inside, 0], xy[inside, 1], z[inside]
        depth = frame.depth_m[y, x]
        valid = np.isfinite(depth) & (depth > 0)
        return bool(valid.mean() >= .8 and ((depth-z > .10+.001*z*z) & valid).mean() >= .8)

    def _recover(self, frame, points, descriptor, unavailable):
        if descriptor is None: return 0, 'new_no_identity_descriptor'
        candidates = []
        for identifier, obj in self.objects.items():
            if identifier in unavailable or not obj['descriptor']: continue
            old = np.asarray(obj['descriptor'], np.float32)
            if old.shape != descriptor.shape: raise ValueError('Appearance descriptor dimension changed')
            similarity = float(old @ descriptor)
            if similarity < self.config['reid_similarity']: continue
            if obj['status'] != 'missing' and not self._old_location_free(frame, obj['points_world']): continue
            candidates.append((similarity, identifier))
        candidates.sort(reverse=True)
        verified = []
        for similarity, identifier in candidates[:int(self.config['max_reid_candidates'])]:
            error, support = _shape_match(points, self.objects[identifier]['points_world'],
                                          self.config['shape_threshold_m'])
            if error <= self.config['shape_threshold_m'] and support >= self.config['shape_min_support']:
                verified.append((similarity, identifier))
        if not verified: return 0, 'new_no_reidentification_match'
        if len(verified) > 1 and verified[0][0]-verified[1][0] < self.config['reid_margin']:
            return -1, 'ambiguous_reidentification'
        return verified[0][1], 'appearance_and_shape_reidentified'

    def _confirm_reidentification(self, identifier, points, descriptor):
        previous = self.pending_reidentifications.get(identifier)
        count = 1
        center = np.asarray(points).mean(0)
        if (previous and previous['step'] == self._step-1
                and float(np.asarray(previous['descriptor']) @ descriptor) >= self.config['reid_similarity']
                and float(np.linalg.norm(center-np.asarray(previous['center']))) <= .25):
            count = previous['count']+1
        self.pending_reidentifications[identifier] = dict(step=self._step, count=count,
            descriptor=descriptor.tolist(), center=center.tolist())
        if count < self.config['reid_confirm_observations']: return False
        del self.pending_reidentifications[identifier]
        return True

    @torch.no_grad()
    def update(self, frame, frame_instances, segments, projection, descriptors=None, audit=False):
        if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
            raise RuntimeError('OnlineInstances requires FP32 with autocast disabled')
        if (self._last_timestamp_ns is not None and frame.timestamp_ns <= self._last_timestamp_ns
                or frame.frame_id == self._last_frame_id):
            raise ValueError('Instance frames require increasing timestamps and distinct IDs')
        mask = torch.as_tensor(frame_instances, device=self.device)
        if mask.shape != frame.depth_m.shape or mask.dtype not in (torch.uint16, torch.int32, torch.int64):
            raise ValueError('Frame instances must be an aligned integer HxW map')
        mask = mask.long()
        if (mask < 0).any(): raise ValueError('Negative frame instance ID')
        records = {int(s['frame_instance_id']): s for s in segments if s.get('is_thing', True) and int(s['frame_instance_id']) > 0}
        if len(records) != len([s for s in segments if s.get('is_thing', True) and int(s['frame_instance_id']) > 0]):
            raise ValueError('Duplicate frame instance metadata')
        present = set(mask.unique().cpu().tolist())-{0}
        if not present.issubset(records): raise ValueError('Instance pixels missing segment metadata')
        descriptors = {int(k): _unit(v) for k, v in (descriptors or {}).items()}
        dimensions = {len(v) for v in descriptors.values() if v is not None}
        dimensions.update(len(o['descriptor']) for o in self.objects.values() if o['descriptor'])
        if len(dimensions) > 1: raise ValueError('Appearance descriptor dimension changed')
        keys = torch.as_tensor(projection['voxel_indices'], device=self.device)
        anchors = torch.as_tensor(projection['surface_anchor_world'], device=self.device)
        cleared = torch.as_tensor(projection['cleared_voxel_indices'], device=self.device)
        resets = torch.as_tensor(projection['reset_voxel_indices'], device=self.device)
        if (keys.dtype != torch.int64 or keys.ndim != 2 or keys.shape[1:] != (3,)
                or anchors.shape != keys.shape or anchors.dtype != torch.float32 or not torch.isfinite(anchors).all()
                or len(keys) != len(torch.unique(keys, dim=0))):
            raise ValueError('Expected unique voxel keys and matching finite FP32 anchors')
        slots, exists = self.semantic_state.addresses(keys)
        if not exists.all(): raise ValueError('Instance projection must refer to allocated semantic blocks')
        weights = projection.get('weights')
        if weights is not None:
            weights = torch.as_tensor(weights, device=self.device)
            if (weights.shape != (len(keys),) or weights.dtype != torch.float32
                    or not torch.isfinite(weights).all() or (weights <= 0).any()):
                raise ValueError('Expected a finite positive FP32 weight per projected voxel')
        self._step += 1
        self._grow()
        changed = torch.unique(torch.cat((cleared, resets)), dim=0)
        self._clear(changed)
        self._prune_missing(int(frame.timestamp_ns))
        for obj in self.objects.values():
            if obj['status'] in ('active', 'tentative'): obj['status'] = 'unobserved'

        pose = torch.tensor(frame.T_map_camera, device=self.device)
        K = torch.tensor(frame.K, device=self.device)
        depth, shape_reliable = None, None
        if self.measured_shape:
            import torch.nn.functional as F
            depth = torch.tensor(frame.depth_m, device=self.device)
            good = torch.isfinite(depth) & (depth > 0) & (depth <= 7.)
            lo = -F.max_pool2d(-torch.where(good, depth, torch.inf)[None, None], 3, 1, 1)[0, 0]
            hi = F.max_pool2d(torch.where(good, depth, -torch.inf)[None, None], 3, 1, 1)[0, 0]
            shape_reliable = (F.avg_pool2d(good.float()[None, None], 3, 1, 1)[0, 0] > .999) & (hi-lo <= .05)
            shape_reliable &= torch.tensor(frame.rgb_valid, device=self.device)
            shape_reliable[[0, -1], :] = False; shape_reliable[:, [0, -1]] = False
        camera = (anchors-pose[:3, 3]) @ pose[:3, :3]
        uv = camera[:, :2]/camera[:, 2:].clamp_min(1e-6)*K.diag()[:2]+K[:2, 2]
        xy = torch.floor(uv).long(); h, w = mask.shape
        inside = ((camera[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h))
        local_ids = torch.zeros(len(keys), dtype=torch.int64, device=self.device)
        local_ids[inside] = mask[xy[inside, 1], xy[inside, 0]].long()
        observations, pending = [], []
        fragment_support = {}
        evidence, claims = [], {}
        for local_id in sorted(present):
            selected = torch.nonzero(local_ids == local_id, as_tuple=True)[0]
            points = (self._measured_points(frame, mask, local_id, depth, shape_reliable, K, pose)
                if self.measured_shape else self._sample(anchors[selected]))
            if min(len(selected), len(points)) < self.config['min_voxels']:
                pending.append(dict(local_id=local_id, global_id=0,
                    reason='insufficient_supported_surface', geometry_probability=0., confirmed=False))
                continue
            labels, counts = self.candidate_ids[slots[selected]], self.candidate_counts[slots[selected]]
            total = counts.sum(1)+self.other_count[slots[selected]]
            # Compact this mask's vote table. The zero sentinel also provides
            # an exact zero runner-up for a single supported identity.
            voters, inverse = torch.unique(labels.reshape(-1), sorted=True, return_inverse=True)
            score = counts.new_zeros(len(voters)+1)
            score.scatter_add_(0, inverse, (counts/total[:, None].clamp_min(1)).reshape(-1))
            voters = torch.cat((voters, voters.new_zeros(1)))
            score.masked_fill_(voters == 0, 0)
            top = torch.topk(score, 2)
            best = int(voters[top.indices[0]])
            probabilities = top.values/len(selected)
            first = float(probabilities[0]); second = float(probabilities[1]) if len(probabilities) > 1 else 0.
            if self.measured_shape and best > 0 and second >= .04 and second*len(selected) >= 2.:
                # Record the other object only if its existing voxels really vote for this mask.
                fragment_support[local_id] = (int(voters[top.indices[1]]), second*len(selected))
            descriptor = descriptors.get(local_id)
            reason = 'new_unmapped_surface'
            if first >= self.config['direct_min_probability']:
                if first-second < self.config['direct_margin']:
                    best, reason = -1, 'ambiguous_geometry'
                elif self.objects[best]['status'] == 'missing':
                    best, reason = 0, 'previous_identity_missing'
                else:
                    old = np.asarray(self.objects[best]['descriptor'], np.float32)
                    if descriptor is not None and old.size and old.shape != descriptor.shape:
                        raise ValueError('Appearance descriptor dimension changed')
                    if descriptor is not None and old.size and float(old @ descriptor) < self.config['appearance_veto']:
                        best, reason = -1, 'appearance_conflict_on_occupied_surface'
                    else: reason = 'voxel_probability_association'
            elif first > 0:
                best, reason = self._weak_association(best, top.values, labels, descriptor, records[local_id])
            else: best = 0
            # Before division by len(selected), score already holds M(l,g) for every ID.
            evidence.append((voters[:-1], score))
            if best > 0:
                claims.setdefault(best, []).append(len(observations))
            observations.append(dict(local_id=local_id, selected=selected, points=points,
                descriptor=descriptor, global_id=best, reason=reason, score=first))

        # Gate only competing forward matches, using all valid masks for the reverse vote.
        contested = [g for g, rows in claims.items() if len(rows) > 1]
        if contested:
            targets = torch.tensor(contested, dtype=torch.int64, device=self.device)
            columns = []
            for voters, score in evidence:
                index = torch.searchsorted(voters, targets)
                hit = voters[index.clamp_max(len(voters)-1)] == targets
                columns.append(torch.where(hit, score[index], 0))
            columns = torch.stack(columns)
            strongest, winners = columns.max(0)
            winners = winners.masked_fill(strongest / columns.sum(0) < .60, -1)
            for g, winner in zip(contested, winners.tolist()):
                for row in claims[g]:
                    if row != winner:
                        observations[row].update(global_id=-1, reason='reverse_geometry_conflict')
            if self.measured_shape:
                resolve_competition(self, observations, claims, contested, records)

        associations, used, created, recovered = pending, set(), [], []
        # Both direct and batched writes use slots in association order. Keep
        # only this frame's mapping from projection slots to vote weights.
        self._vote_weights = None
        if weights is not None:
            ordered_slots, order = slots.sort()
            self._vote_weights = ordered_slots, weights[order]
        audit_weights = []
        written_keys, written_ids, rescaled_keys = [], [], []
        # Preserve the original order for recovery and new IDs.
        for item in sorted(observations, key=lambda x: (-x['score'], x['local_id'])):
            identifier, reason = item['global_id'], item['reason']
            if identifier in used:
                identifier, reason = -1, 'same_frame_identity_conflict'
            if identifier == 0 and 'split_from' not in item:
                identifier, reason = self._recover(frame, item['points'], item['descriptor'], used)
            if identifier > 0 and reason == 'appearance_and_shape_reidentified':
                used.add(identifier)
                if not self._confirm_reidentification(identifier, item['points'], item['descriptor']):
                    identifier, reason = -1, 'pending_reidentification_confirmation'
            if identifier == 0:
                identifier = self.next_id; self.next_id += 1
                self.objects[identifier] = dict(global_id=identifier, status='tentative',
                    first_seen_ns=int(frame.timestamp_ns), last_seen_ns=int(frame.timestamp_ns),
                    observations=0, confirmation_streak=0, last_observed_step=-1, confirmed=False,
                    class_counts={}, confidence=1e-6, descriptor=[], points_world=[], missing_since_ns=None)
                created.append(identifier)
                if 'split_from' in item:
                    self.objects[identifier]['split_from'] = item['split_from']
                    transfer_votes(self, slots[item['selected']], item['split_from'], identifier)
            if identifier > 0:
                if reason == 'appearance_and_shape_reidentified': recovered.append(identifier)
                used.add(identifier)
                obj = self.objects[identifier]
                obj['observations'] += 1; obj['last_seen_ns'] = int(frame.timestamp_ns)
                obj['confirmation_streak'] = (obj['confirmation_streak']+1
                    if obj['last_observed_step'] == self._step-1 else 1)
                obj['last_observed_step'] = self._step
                obj['confirmed'] = obj['confirmed'] or obj['confirmation_streak'] >= self.config['confirm_observations']
                obj['status'] = 'active' if obj['confirmed'] else 'tentative'
                obj['missing_since_ns'] = None
                class_id = str(int(records[item['local_id']].get('dataset_label', 0)))
                obj['class_counts'][class_id] = obj['class_counts'].get(class_id, 0)+1
                majority_votes = max(obj['class_counts'].values(), default=0)
                obj['confidence'] = float(min(1.0, max(1e-6, majority_votes/(obj['observations']+3.0))))
                promote_if_supported(self, obj, identifier, class_id, item['score'])
                if item['descriptor'] is not None:
                    old = np.asarray(obj['descriptor'], np.float32)
                    mixed = item['descriptor'] if not old.size else .9*old+.1*item['descriptor']
                    obj['descriptor'] = _unit(mixed).tolist()
                obj['points_world'] = item['points'].tolist()
                if audit and weights is not None:
                    audit_weights.append(weights[item['selected']])
                chosen = item['selected']; ids = torch.full((len(chosen),), identifier, dtype=torch.int64, device=self.device)
                rescaled = self._write(slots[chosen], ids)
                written_keys.append(keys[chosen]); written_ids.append(ids); rescaled_keys.append(keys[chosen][rescaled])
            associations.append(dict(local_id=item['local_id'], global_id=max(identifier, 0),
                confirmed=bool(identifier > 0 and self.objects[identifier]['confirmed']),
                reason=reason, geometry_probability=item['score']))
        if self.measured_shape and abs(self.semantic_state.voxel_size-.04) <= 1e-6:
            observe_fragments(self.objects, associations, fragment_support)
        # Bound proposal memory by objects, retaining only the immediately preceding attempt.
        self._vote_weights = None
        self.pending_reidentifications = {k: v for k, v in self.pending_reidentifications.items()
                                          if v['step'] == self._step}
        # A top-three replacement can remove the last vote even without a clear.
        self._prune_missing(int(frame.timestamp_ns))
        self._last_timestamp_ns, self._last_frame_id = int(frame.timestamp_ns), frame.frame_id
        result = dict(associations=sorted(associations, key=lambda x: x['local_id']), created_ids=created,
            reidentified_ids=recovered, cleared_voxels=len(changed), objects=len(self.objects), next_id=self.next_id,
            active_objects=sum(o['status'] == 'active' for o in self.objects.values()),
            missing_objects=sum(o['status'] == 'missing' for o in self.objects.values()),
            pending_observations=sum(a['global_id'] == 0 for a in associations),
            updated_voxels=sum(len(x) for x in written_keys))
        if audit:
            assigned = torch.cat(written_keys) if written_keys else keys[:0]
            ids = torch.cat(written_ids) if written_ids else torch.empty(0, dtype=torch.int64, device=self.device)
            result['audit'] = dict(assigned_voxel_indices=assigned.clone(), assigned_global_ids=ids.clone(),
                assigned_weights=torch.cat(audit_weights) if audit_weights else torch.ones(len(ids), device=self.device),
                cleared_voxel_indices=cleared.clone(),
                reset_voxel_indices=resets.clone(), renormalized_voxel_indices=(torch.cat(rescaled_keys)
                    if rescaled_keys else keys[:0]).clone())
        return result

    def _weak_association(self, best, votes, labels, descriptor, record):
        pending = -1, 'weak_geometry_evidence'
        obj = self.objects[best]
        if obj['status'] == 'missing' or descriptor is None or not obj['descriptor']:
            return pending
        label = int(record.get('dataset_label') or 0)
        counts = obj['class_counts']
        if label <= 0 or 2*counts.get(str(label), 0) <= sum(counts.values()):
            return pending
        # Empty rows contribute zero to every ID. Normalize the original votes
        # on the same supported rows, keeping full-view scores for frame arbitration.
        supported = labels.any(1).sum().view(1)
        first, second, n = torch.cat((votes, supported)).tolist()
        if (n < 12 or first/n < self.config['direct_min_probability']
                or (first-second)/n < self.config['direct_margin']):
            return pending
        old = _unit(obj['descriptor'])
        if old is not None and old @ descriptor >= max(.70, self.config['appearance_veto']):
            return best, 'weak_geometry_appearance_association'
        return pending

    def _voxel_keys(self, ids):
        return self.semantic_state._gpu_block_keys[ids//512]*8+self.semantic_state._local[ids % 512]

    @torch.no_grad()
    def export(self):
        self._grow()
        used = len(self.semantic_state.block_keys)*512
        rows = torch.nonzero(self.candidate_ids[:used].any(1), as_tuple=True)[0]
        counts, labels, other = self.candidate_counts[rows], self.candidate_ids[rows], self.other_count[rows]
        weight, column = counts.max(1)
        winners = labels.gather(1, column[:, None])[:, 0]
        winners = torch.where(weight > other, winners, 0)
        values = dict(voxel_indices=self._voxel_keys(rows), candidate_ids=labels,
            candidate_counts=counts, other_count=other, candidate_instance_id=winners,
            instance_id=self.published_ids(winners),
            probability=weight/(counts.sum(1)+other).clamp_min(1))
        output = {k: v.cpu().numpy().copy() for k, v in values.items()}
        order = np.lexsort(output['voxel_indices'].T[::-1])
        output = {k: v[order] for k, v in output.items()}
        output.update(catalog_json=np.asarray(json.dumps(self.objects, sort_keys=True)),
                      next_id=np.int64(self.next_id))
        return output

    @torch.no_grad()
    def checkpoint(self):
        self._grow(); used = len(self.semantic_state.block_keys)*512
        result = dict(block_indices=np.asarray(self.semantic_state.block_keys, np.int64).reshape(-1, 3),
            candidate_ids=self.candidate_ids[:used].cpu().numpy().copy(),
            candidate_counts=self.candidate_counts[:used].cpu().numpy().copy(),
            other_count=self.other_count[:used].cpu().numpy().copy(),
            catalog_json=np.asarray(json.dumps(self.objects, sort_keys=True)), next_id=np.int64(self.next_id),
            config_json=np.asarray(json.dumps(self.config, sort_keys=True)),
            missing_steps_json=np.asarray(json.dumps(self._missing_steps)),
            step=np.int64(self._step), pending_reidentifications_json=np.asarray(json.dumps(self.pending_reidentifications)),
            last_timestamp_ns=np.int64(-1 if self._last_timestamp_ns is None else self._last_timestamp_ns),
            last_frame_id=np.asarray(self._last_frame_id or ''))
        if self.measured_shape: result['measured_shape'] = np.bool_(True)
        if self.bounded_reid: result['bounded_reid'] = np.bool_(True)
        return result

    @classmethod
    @torch.no_grad()
    def from_checkpoint(cls, data, semantic_state):
        blocks = np.asarray(data['block_indices'])
        np.testing.assert_array_equal(blocks, np.asarray(semantic_state.block_keys).reshape(-1, 3))
        result = cls(semantic_state, json.loads(str(np.asarray(data['config_json']).item())),
            measured_shape=bool(np.asarray(data['measured_shape']).item()) if 'measured_shape' in data else False,
            bounded_reid=bool(np.asarray(data['bounded_reid']).item()) if 'bounded_reid' in data else False)
        result.next_id = int(np.asarray(data['next_id']).item())
        if not 1 <= result.next_id <= torch.iinfo(torch.int64).max:
            raise ValueError('Invalid next instance ID')
        result.objects = {int(k): v for k, v in json.loads(str(np.asarray(data['catalog_json']).item())).items()}
        result._step = int(np.asarray(data['step']).item())
        result.pending_reidentifications = {int(k): v for k, v in json.loads(
            str(np.asarray(data['pending_reidentifications_json']).item())).items()}
        used = len(blocks)*512
        for name, dtype, shape in [('candidate_ids', np.int64, (used, 3)),
                                   ('candidate_counts', np.float32, (used, 3)), ('other_count', np.float32, (used,))]:
            value = np.asarray(data[name])
            if value.dtype != dtype or value.shape != shape or not np.isfinite(value).all() or (value < 0).any():
                raise ValueError('Invalid instance checkpoint: '+name)
            getattr(result, name)[:used] = torch.as_tensor(value, device=result.device)
        labels = result.candidate_ids[:used]
        if labels.numel() and int(labels.max()) >= result.next_id: raise ValueError('Instance checkpoint has unknown ID')
        if any(not 0 < i < result.next_id for i in result.objects):
            raise ValueError('Invalid catalog ID')
        counts = result.candidate_counts[:used]
        if ((labels == 0) != (counts == 0)).any(): raise ValueError('Candidate ID/count validity differs')
        if any(((labels[:, a] == labels[:, b]) & (labels[:, a] > 0)).any()
               for a, b in [(0, 1), (0, 2), (1, 2)]):
            raise ValueError('Duplicate candidate ID in checkpoint voxel')
        for identifier, obj in result.objects.items():
            if obj['global_id'] != identifier or obj['status'] not in ('active', 'tentative', 'unobserved', 'missing'):
                raise ValueError('Invalid instance object catalog')
            points = np.asarray(obj['points_world'])
            if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all():
                raise ValueError('Invalid instance surface sample')
            if obj['descriptor']: _unit(obj['descriptor'])
        result._support_delta(labels[:0], labels)
        if not (result._support.keys() | result.pending_reidentifications.keys()) <= result.objects.keys():
            raise ValueError('Unknown instance ID in checkpoint')
        stamp = int(np.asarray(data['last_timestamp_ns']).item())
        if 'missing_steps_json' in data:
            result._missing_steps = {int(k): v for k, v in json.loads(
                str(np.asarray(data['missing_steps_json']).item())).items()}
            if (result._missing_steps.keys() != result.objects.keys() - result._support.keys()
                    or any(type(v) is not int or not 0 <= v <= result._step
                           for v in result._missing_steps.values())):
                raise ValueError('Invalid missing instance history')
        result._prune_missing(stamp)
        result._last_timestamp_ns = None if stamp < 0 else stamp
        result._last_frame_id = str(np.asarray(data['last_frame_id']).item()) or None
        return result


def check(device='cpu'):
    from types import SimpleNamespace
    from online_semantic_state import OnlineSemanticState
    state = OnlineSemanticState(device=device, initial_blocks=1)
    mapping = OnlineInstances(state)
    h, w = 20, 24
    depth = np.full((h, w), 2., np.float32)
    K = np.array([[30, 0, w/2], [0, 30, h/2], [0, 0, 1]], np.float32)
    yy, xx = np.mgrid[5:15, 5:17]
    points = np.stack(((xx+.5-K[0, 2])/30*2, (yy+.5-K[1, 2])/30*2, np.full_like(xx, 2)), -1).astype(np.float32).reshape(-1, 3)
    keys = np.unique(np.floor(points/.05).astype(np.int64), axis=0)
    anchors = (keys.astype(np.float32)+.5)*.05; anchors[:, 2] = 2
    keys = torch.tensor(keys, device=device); anchors = torch.tensor(anchors, device=device)
    state.addresses(keys, allocate=True)
    empty = keys[:0]
    trace = dict(voxel_indices=keys, surface_anchor_world=anchors,
                 cleared_voxel_indices=empty, reset_voxel_indices=empty)
    mask = np.zeros((h, w), np.int64); mask[4:16, 4:18] = 7
    segment = [dict(frame_instance_id=7, dataset_label=5, is_thing=True)]
    for tick in range(1, 5):
        frame = SimpleNamespace(frame_id=str(tick), timestamp_ns=tick, depth_m=depth,
                                K=K, T_map_camera=np.eye(4, dtype=np.float32))
        row = mapping.update(frame, mask, segment, trace, {7: [1., 0.]}, audit=True)
        assert row['associations'][0]['global_id'] == 1
    # No detection and no free-space clear is unobserved, never missing.
    frame.frame_id='hidden'; frame.timestamp_ns=5
    hidden = mapping.update(frame, mask*0, [], {**trace, 'voxel_indices': empty, 'surface_anchor_world': anchors[:0]})
    assert mapping.objects[1]['status'] == 'unobserved' and hidden['missing_objects'] == 0
    snapshot = mapping.checkpoint(); restored = OnlineInstances.from_checkpoint(snapshot, state)
    for name, value in mapping.export().items(): np.testing.assert_array_equal(restored.export()[name], value)
    # Clear all physical support, retaining the identity record for later reID.
    frame.frame_id='removed'; frame.timestamp_ns=6
    mapping.update(frame, mask*0, [], {**trace, 'voxel_indices': empty,
        'surface_anchor_world': anchors[:0], 'cleared_voxel_indices': keys})
    assert mapping.objects[1]['status'] == 'missing' and len(mapping.export()['instance_id']) == 0
    frame.frame_id='different'; frame.timestamp_ns=7
    row = mapping.update(frame, mask, segment, trace, {7: [0., 1.]})
    assert row['associations'][0]['global_id'] == 2 and mapping.next_id == 3
    assert not mapping.export()['instance_id'].any()  # Candidate evidence is not stable publication.
    frame.frame_id='remove_second'; frame.timestamp_ns=8
    mapping.update(frame, mask*0, [], {**trace, 'voxel_indices': empty,
        'surface_anchor_world': anchors[:0], 'cleared_voxel_indices': keys})
    shifted_anchors = anchors+torch.tensor([.2, 0., 0.], device=device)
    shifted_keys = torch.floor(shifted_anchors/.05).long()
    state.addresses(shifted_keys, allocate=True)
    shifted_trace = {**trace, 'voxel_indices': shifted_keys, 'surface_anchor_world': shifted_anchors}
    frame.T_map_camera[0, 3] = .2
    frame.frame_id='recover_first'; frame.timestamp_ns=9
    row = mapping.update(frame, mask, segment, shifted_trace, {7: [1., 0.]})
    assert row['associations'][0]['global_id'] == 0 and mapping.objects[1]['status'] == 'missing'
    mapping = OnlineInstances.from_checkpoint(mapping.checkpoint(), state)
    frame.frame_id='recover_confirmed'; frame.timestamp_ns=10
    row = mapping.update(frame, mask, segment, shifted_trace, {7: [1., 0.]})
    assert row['associations'][0]['global_id'] == 1 and row['reidentified_ids'] == [1]
    assert (mapping.export()['instance_id'] == 1).all() and mapping.next_id == 3

    # Seed opposite ends of the surface. Only the first ID has an appearance.
    weak = OnlineInstances(state)

    def observe(tick, rows, label=5, vector=(1., 0.)):
        frame = SimpleNamespace(frame_id=str(tick), timestamp_ns=tick, depth_m=depth,
                                K=K, T_map_camera=np.eye(4, dtype=np.float32))
        view = dict(trace, voxel_indices=keys[rows], surface_anchor_world=anchors[rows])
        return weak.update(frame, mask, [dict(segment[0], dataset_label=label)], view,
                           {7: vector} if vector is not None else {})

    def expect_pending(tick, rows, **kwargs):
        row = observe(tick, rows, **kwargs)
        assert row['associations'][0]['reason'] == 'weak_geometry_evidence', row['associations']
        assert row['updated_voxels'] == 0 and not row['created_ids']

    observe(1, slice(12))
    observe(2, slice(-12, None), vector=None)
    expanded = slice(None, -12)
    expect_pending(3, expanded, label=6)
    expect_pending(4, expanded, vector=(.6, .8))
    expect_pending(5, expanded, vector=None)
    expect_pending(6, slice(12, None))  # The second ID has no descriptor.
    expect_pending(7, slice(None, -1))  # 12 vs 11, still too close on supported rows.
    weak.objects[1]['status'] = 'missing'  # Stale votes must not revive a missing ID.
    expect_pending(8, expanded)
    weak.objects[1]['status'] = 'unobserved'
    observe(9, slice(12), label=6)
    expect_pending(10, expanded)  # Tied class history.
    observe(11, slice(12))
    expect_pending(12, slice(1, -12))  # Only 11 supported voxels.
    expect_pending(13, slice(None))  # Tied geometry.
    # 12 vs 6: the lead is 6/114 over the entire view, but 6/18 on known surface.
    row = observe(14, slice(None, -6))
    match = row['associations'][0]
    assert match['global_id'] == 1 and match['reason'] == 'weak_geometry_appearance_association'
    assert 0 < match['geometry_probability'] < weak.config['direct_min_probability']
    assert weak.objects[1]['confidence'] == 3/7
    # On the next frame only the newly seen surface remains.
    row = observe(15, slice(12, -12))
    assert row['associations'][0]['global_id'] == 1 and row['associations'][0]['geometry_probability'] == 1.

    # Exactly 12 supported voxels, each with half a vote after other evidence.
    weak = OnlineInstances(state)
    observe(1, slice(12))
    slots, _ = state.addresses(keys[:12])
    weak.other_count[slots] = 1.
    match = observe(2, slice(None))['associations'][0]
    assert match['global_id'] == 1 and math.isclose(match['geometry_probability'], 6/len(keys), rel_tol=1e-6)
    return dict(passed=True, device=device, checks=['stable_ID', 'unseen_not_removed',
        'checkpoint_exact', 'geometry_clears_support', 'replacement_gets_new_ID',
        'tentative_not_published', 'moved_reidentification_two_frame_confirmation',
        'pending_reidentification_survives_checkpoint', 'weak_geometry_guards',
        'weak_geometry_supported_margin', 'weak_geometry_new_surface_keeps_ID'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true'); parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if not args.check: parser.error('Use --check')
    print(json.dumps(check(args.device)))
