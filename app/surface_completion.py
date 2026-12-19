"""One-hop semantic and instance completion for a committed voxel snapshot.

Reads only fused state. No feedback into integration, occupancy or tracking.
The current G1 grid is 4 cm. At this resolution exactly six neighbour
centres are within 5 cm of a voxel centre.
"""
import math
import torch

from instance_conflicts import publishable

RADIUS_M = .05
_FACES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))


def address_query(source, keys, cube):
    """One extra cell per face keeps the ROI result independent of its crop."""
    if cube is None:
        ids, exists = source.addresses(keys, allocate=False)
        return ids, exists, None
    lower, count = cube
    if type(count) is not int or count <= 0 or len(keys) != count ** 3:
        raise ValueError('Cube key count does not match its side length')
    halo_ids, _ = source.cube_addresses(tuple(int(x)-1 for x in lower), count+2)
    halo = halo_ids.view((count+2,)*3)
    ids = halo[1:-1, 1:-1, 1:-1].reshape(-1)
    return ids, ids >= 0, halo


def _neighbours(source, keys, halo, targets):
    if halo is None:
        rows = torch.nonzero(targets, as_tuple=True)[0]
        delta = keys.new_tensor(_FACES)
        around = keys[rows, None, :] + delta[None]
        slots, _ = source.addresses(around.reshape(-1, 3), allocate=False)
        return rows, slots.reshape(-1, 6)
    # Avoid expanding every unknown cell in a large ROI to six lookups.
    safe = halo.clamp_min(0)
    mask = (halo >= 0) & (source.weight[safe] > 0) & ~source.blocked[safe]
    touches = (mask[:-2, 1:-1, 1:-1] | mask[2:, 1:-1, 1:-1] |
               mask[1:-1, :-2, 1:-1] | mask[1:-1, 2:, 1:-1] |
               mask[1:-1, 1:-1, :-2] | mask[1:-1, 1:-1, 2:])
    rows = torch.nonzero(targets & touches.reshape(-1), as_tuple=True)[0]
    side = halo.size(0)
    n = side-2
    offset = rows + 2*(rows//n) + (2*n+4)*(rows//(n*n)) + side*side + side + 1
    jumps = keys.new_tensor((-side*side, side*side, -side, side, -1, 1))
    return rows, halo.flatten()[offset[:, None]+jumps]


def _confirmed_classes(instances, slots):
    """Resolve the same vote winner and publication rules as a direct query."""
    stable = []
    for gid, obj in instances.objects.items():
        votes = obj.get('class_counts')
        if votes and publishable(instances, gid, obj):
            label = min(votes, key=lambda k: (-votes[k], int(k)))
            stable.append((int(gid), int(label)-1))
    if not stable:
        return None
    ids, labels = slots.new_tensor(sorted(stable)).T.contiguous()
    counts, col = instances.candidate_counts[slots].max(-1)
    raw = instances.candidate_ids[slots].gather(-1, col.unsqueeze(-1)).squeeze(-1)
    k = torch.searchsorted(ids, raw).clamp_max_(len(stable)-1)
    live = (raw == ids[k]) & (counts > instances.other_count[slots])
    return torch.where(live, raw, 0), labels[k]


def complete_snapshot(source, instances, keys, halo, ids, occupancy,
                      probability, weight, known, label, instance_id):
    """Modify only output buffers. Preserve exact labels and all existing IDs."""
    # A different grid needs its own spatial stencil.
    if not RADIUS_M/math.sqrt(2) < source.voxel_size <= RADIUS_M:
        return
    blocked = (ids >= 0) & source.blocked[ids.clamp_min(0)]
    eligible = (occupancy != 1) & ~blocked
    targets = eligible & (~known | ((label >= 2) & (instance_id == 0)))
    rows, slots = _neighbours(source, keys, halo, targets)
    if not len(rows):
        return
    safe = slots.clamp_min(0)
    usable = (slots >= 0) & ~source.blocked[safe]
    support = torch.where(usable, source.weight[safe], 0.)
    # All six distances are equal. Prefer the most observed surface, then
    # the fixed face order. Read original evidence even for a multi-row fill.
    strongest, pos = support.max(1)
    donor = safe.gather(1, pos[:, None]).squeeze(1)
    fill = ~known[rows] & (strongest > 0)
    dst = rows[fill]
    src = donor[fill]
    prob = source.weighted_sum[src] / strongest[fill, None]
    probability[dst] = prob
    weight[dst] = strongest[fill]
    label[dst] = prob.argmax(1)
    known[dst] = True
    if instances is None:
        return
    # Restrict attachment to a confirmed same-class object. If distinct
    # neighbouring IDs compete, leave the boundary unassigned.
    votes = _confirmed_classes(instances, safe)
    if votes is None:
        return
    obj, cls = votes
    ok = ((support > 0) & (obj > 0) & (cls == label[rows, None]) &
          (label[rows, None] >= 2) & (instance_id[rows, None] == 0))
    choice = torch.where(ok, obj, 0).amax(1)
    conflict = (ok & (obj != choice[:, None])).any(1)
    attach = (choice > 0) & ~conflict
    instance_id[rows[attach]] = choice[attach]
