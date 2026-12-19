"""Reversible same-class links used only when reading a committed 4 cm map."""
from itertools import combinations
import numpy as np
from instance_conflicts import publishable


def observe(objects, associations, overlap):
    """Co-occurrence veto is permanent. No previously separate track is deleted."""
    active = sorted({a['global_id'] for a in associations if a['global_id'] > 0})
    for u, v in combinations(active, 2):
        smaller = objects[u]
        ban = smaller.setdefault('n8_distinct', [])
        if v not in ban:
            ban.append(v)
        smaller.get('n8_contacts', {}).pop(str(v), None)
    for a in associations:
        u = a['global_id']
        if u <= 0 or a['local_id'] not in overlap:
            continue
        v, mass = overlap[a['local_id']]
        if v <= 0 or v == u or v not in objects:
            continue
        x, y = sorted((u, v))
        if y in objects[x].get('n8_distinct', ()):
            continue
        record = objects[x].setdefault('n8_contacts', {}).setdefault(str(y), [0, 0.])
        record[0] += 1
        record[1] += mass


def majority(obj):
    counts = obj['class_counts']
    if not counts:
        return 0
    best = max(counts, key=counts.get)
    return int(best) if counts[best] >= .75*obj['observations'] else 0


def select(tracker):
    """Repeated shared voxel support, appearance and a hard exclusion on same-frame masks.
    One-to-one edges only, never a transitive union. Re-evaluate all links after each commit.
    """
    candidates = []
    for u, a in tracker.objects.items():
        if not a.get('n8_contacts') or a.get('split_from') or not publishable(tracker, u, a):
            continue
        for key, (n, mass) in a['n8_contacts'].items():
            v = int(key)
            if n < 3 or mass < 30 or v in a.get('n8_distinct', ()):
                continue
            b = tracker.objects.get(v)
            if not b or b.get('split_from') or not publishable(tracker, v, b):
                continue
            c = majority(a)
            if c <= 2 or c != majority(b) or not a['descriptor'] or not b['descriptor']:
                continue
            left, right = tracker._support.get(u, 0), tracker._support.get(v, 0)
            if min(left, right) < 64:
                continue
            # Two views of a chair can have quite different descriptors. Only
            # relax similarity for very small remnants with repeated contact.
            sim = float(np.dot(a['descriptor'], b['descriptor']))
            if sim < (.53 if n >= 10 and min(left,right)*3 < max(left,right) else .62):
                continue
            x = np.asarray(a['points_world'], dtype=np.float32)
            y = np.asarray(b['points_world'], dtype=np.float32)
            if min(len(x), len(y)) < 12:
                continue
            # The stored samples are from the most recent view. For two
            # partial ends, require strong direct voxel overlap across views.
            gap = np.maximum(x.min(0)-y.max(0), y.min(0)-x.max(0)).clip(min=0)
            if float(gap@gap) <= .12**2:
                d = (x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*(x@y.T)
                close = max((d.min(0)<.12**2).mean(),(d.min(1)<.12**2).mean()) >= .10
            else:
                close = False
            if not close and not (sim >= .80 and mass >= 200 and float(gap@gap) <= .60**2):
                continue
            main, tail = (u,v) if left >= right else (v,u)
            candidates.append((-n,-sim,-mass,main,tail))
    busy = set()
    out = {}
    for _,_,_,main,tail in sorted(candidates):
        if main not in busy and tail not in busy:
            out[tail] = main
            busy.update((main,tail))
    return out


def links(tracker):
    if tracker is None or not tracker.measured_shape or abs(tracker.semantic_state.voxel_size-.04) > 1e-6:
        return {}
    if getattr(tracker, '_n8_at', None) != tracker._step:
        tracker._n8_links = select(tracker)
        tracker._n8_at = tracker._step
    return tracker._n8_links


def relabel(ids, aliases):
    if not aliases:
        return ids
    # Main IDs are never tails, so ordering cannot produce a chain.
    for tail, main in aliases.items():
        ids.masked_fill_(ids == tail, main)
    return ids
