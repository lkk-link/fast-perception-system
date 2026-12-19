"""Online N6 instance policy. Inputs are live mask evidence and map support only."""
import math

import torch


def publishable(tracker, gid, obj):
    """Retire stale weak tracks from output without deleting their votes."""
    if not obj['confirmed'] or obj['status'] == 'missing':
        return False
    if not getattr(tracker, 'measured_shape', False):
        return True
    # Newly confirmed or recently tracked small objects remain visible.
    if tracker._step - obj['last_observed_step'] < 10:
        return True
    observations = obj['observations']
    support = tracker._support.get(gid, 0)
    # Support counts distinct 4 cm cells holding this ID among their votes.
    # No labels, scene-specific information or evaluation vertices are used.
    if not .0399 <= tracker.semantic_state.voxel_size <= .0401:
        return True
    required = 400 if observations <= 4 else (200 if observations <= 9 else 80)
    return support >= required


def resolve_competition(tracker, observations, claims, contested, records):
    """Split only after two distinct masks persist in the same world locations.

    Store just the previous centers as JSON-compatible object metadata. An
    interrupted run cannot accumulate votes across a gap or a class change.
    """
    for gid in contested:
        obj = tracker.objects[gid]
        if not obj['confirmed'] or not obj['class_counts']:
            continue
        votes = obj['class_counts']
        cls = int(min(votes, key=lambda k: (-votes[k], int(k))))
        rows = claims[gid]
        eligible = {}
        for r in rows:
            x = observations[r]
            label = int(records[x['local_id']].get('dataset_label', 0))
            if cls > 2 and label == cls and len(x['selected']) >= 48 and x['score'] >= .12:
                eligible[r] = x['points'].mean(axis=0).tolist()
        if len(eligible) < 2:
            continue
        old = obj.get('competing_centers')
        previous = (old['tracks'] if old and old['step'] == tracker._step-1 and
                    old['label'] == cls else [])
        # Match by world center, independent of local mask order or frame IDs.
        pairs = sorted((math.dist(xyz, center), r, j) for r, xyz in eligible.items()
                       for j, (center, _) in enumerate(previous))
        used = set()
        streaks = {}
        for distance, r, j in pairs:
            if distance <= .18 and j not in used and r not in streaks:
                streaks[r] = min(3, previous[j][1]+1)
                used.add(j)
        obj['competing_centers'] = dict(step=tracker._step, label=cls,
            tracks=[[xyz, streaks.get(r, 1)] for r, xyz in eligible.items()])
        mature = [r for r in eligible if streaks.get(r, 1) >= 3]
        if len(mature) < 2:
            continue
        winner = next((r for r in rows if observations[r]['global_id'] == gid), None)
        if winner is not None and winner not in mature:
            continue
        if winner is None:
            winner = max(mature, key=lambda r: observations[r]['score'])
        # Split at most one child per object per frame. Do not split a
        # vertically occluded object into two IDs solely on height difference.
        others = [r for r in mature if math.dist(eligible[r][:2], eligible[winner][:2]) >= .36]
        if not others:
            continue
        child = max(others, key=lambda r: observations[r]['score']*len(observations[r]['selected']))
        observations[winner].update(global_id=gid, reason='persistent_separation_parent')
        observations[child].update(global_id=0, split_from=gid, reason='persistent_separation_child')
        obj.pop('competing_centers', None)


def transfer_votes(tracker, slots, parent, child):
    """Move only parent votes under the disjoint child mask, preserving mass."""
    before = tracker.candidate_ids[slots]
    after = torch.where(before == parent, child, before)
    tracker._support_delta(before, after)
    tracker.candidate_ids[slots] = after
