"""Extend strict stable-ID matches with unambiguous native same-class overlap."""

from collections import defaultdict
from fractions import Fraction


MIN_IOU = Fraction(7, 20)
MIN_GAP = Fraction(1, 10)
MIN_INTERSECTION = 16


def _dominant(candidates):
    ranked = sorted(candidates, reverse=True)
    best_score, best_id = ranked[0]
    runner_up = ranked[1][0] if len(ranked) > 1 else 0
    return best_id if best_score - runner_up >= MIN_GAP else None


def extend_stable_matches(matches, raw_pairs, proposal_sizes, raw_sizes):
    """Return strict matches plus eligible mutual best pairs, leaving inputs untouched.

    raw_pairs counts positive, same-class intersections with confirmed native IDs.
    Sizes are full eligible masks in the same ROI, including unmatched cells.
    Every raw pair participates in the IoU ranking before acceptance filters.
    """
    by_proposal, by_native = defaultdict(list), defaultdict(list)
    scores = {}
    for (proposal_id, native_id), count in raw_pairs.items():
        overlap = int(count)
        if overlap <= 0:
            continue
        proposal_size, native_size = int(proposal_sizes[proposal_id]), int(raw_sizes[native_id])
        score = Fraction(overlap, proposal_size + native_size - overlap)
        scores[proposal_id, native_id] = score
        by_proposal[proposal_id].append((score, native_id))
        by_native[native_id].append((score, proposal_id))

    extended = dict(matches)
    used_native = set(matches.values())
    native_best = {native_id: _dominant(candidates) for native_id, candidates in by_native.items()}
    for proposal_id, candidates in by_proposal.items():
        native_id = _dominant(candidates)
        if proposal_id in extended or native_id is None or native_id in used_native:
            continue
        if native_best[native_id] != proposal_id:
            continue
        overlap = int(raw_pairs[proposal_id, native_id])
        smaller = min(int(proposal_sizes[proposal_id]), int(raw_sizes[native_id]))
        if overlap >= MIN_INTERSECTION and scores[proposal_id, native_id] >= MIN_IOU and 4 * overlap >= 3 * smaller:
            extended[proposal_id] = native_id
            used_native.add(native_id)
    return extended
