"""Exercise N8-P on a synthetic three-class boundary via the real publication path."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import stream_map_output as stream
from online_instances import OnlineInstances
from online_semantic_state import OnlineSemanticState
from test_links import make_obj


def check(device):
    state = OnlineSemanticState(.04, device=device, initial_blocks=1)
    tracker = OnlineInstances(state, measured_shape=True)
    tracker._step = 10
    points, labels, ids = [], [], []
    # Channel 4 is chair, 9 bookshelf, 6 table. Only the last may gain an ID.
    for g, (x, channel) in enumerate([(0, 4), (8, 9), (16, 6)], 1):
        tracker.objects[g] = make_obj(g, channel + 1)
        tracker._support[g] = 130
        for dx in (-1, 1):
            points.append([x + dx, 1, 0])
            labels.append(channel)
            ids.append(g)
    pts = torch.tensor(points, device=device)
    state.update(pts, torch.eye(20, device=device)[labels], 1, 'fixture')
    tracker._grow()
    slots, _ = state.addresses(pts)
    tracker.candidate_ids[slots, 0] = torch.tensor(ids, device=device)
    tracker.candidate_counts[slots, 0] = 4.
    tracker.next_id = 4
    tracker._last_frame_id, tracker._last_timestamp_ns = 'fixture', 1
    m = SimpleNamespace(state=state, device=pts.device, voxel_size=.04,
                        _last_frame_id='fixture', _last_timestamp_ns=1)
    votes = tracker.candidate_ids.clone()
    before = {field: getattr(state, field).clone() for field in state.fields}
    # Replace only the nvblox occupancy query with unknown space.
    def occupancy(mapping, positions):
        return positions.new_zeros((len(positions), 2))
    stream._query_occupancy = occupancy
    grid = stream.CubeKeys((-2, -1, -1), 21)
    keys = np.asarray(grid).reshape(-1, 3).copy()
    dense = stream.query_snapshot(m, tracker, grid)
    sparse = stream.query_snapshot(m, tracker, keys)
    for name in dense:
        np.testing.assert_array_equal(dense[name], sparse[name])
        assert not dense[name].flags.writeable
    np.testing.assert_array_equal(dense.panoptic_void, sparse.panoptic_void)
    def row(x, y):
        return np.flatnonzero((keys == [x, y, 0]).all(1))[0]
    for x, channel, gid in [(0, 4, 1), (8, 9, 2), (16, 6, 3)]:
        i = row(x, 0)
        assert dense["semantic_label"][i] == channel
        assert dense["instance_id"][i] == (0 if gid < 3 else gid)
        assert bool(dense.panoptic_void[i]) == (gid < 3)
        assert dense["instance_id"][row(x + 1, 1)] == gid  # measured
        assert dense["instance_id"][row(x, 1)] == gid      # N5 attachment
    assert torch.equal(votes, tracker.candidate_ids)
    for field, original in before.items():
        assert torch.equal(original, getattr(state, field))
    print("PASS", device, "N8-P chair and bookshelf guard, table fill, N5, read-only cube")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check(sys.argv[1] if len(sys.argv) > 1 else "cpu")
