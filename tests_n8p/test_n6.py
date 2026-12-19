"""Exercise N6 with real CPU tensors, direct and batched association."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch

C = Path(__file__).resolve().parents[1]
for s in ('app','deploy/g1/refinement','deploy/g1/app'):
    sys.path.insert(0, str(C/s))
from online_instances import OnlineInstances
from online_semantic_state import OnlineSemanticState
from rgbd_frame import RGBDFrame
from batched_instance_evidence import install
from surface_completion import _confirmed_classes


class Fixture:
    def __init__(self, batched):
        self.state = OnlineSemanticState(.04, device='cpu', initial_blocks=1)
        self.track = OnlineInstances(self.state, measured_shape=True)
        self.batched = batched
        if batched:
            install(self.track)
        self.rgb = np.zeros((20, 24, 3), np.uint8)
        self.depth = np.full((20,24), 2., np.float32)
        self.K = np.array([[30,0,12],[0,30,10],[0,0,1]],np.float32)
        self.mask = np.zeros((20,24),np.int64)
        self.mask[4:16,3:10] = 7
        self.mask[4:16,14:21] = 8
        y,x = np.nonzero(self.mask)
        self.anchors = torch.tensor(np.column_stack(((x+.5-12)/15,(y+.5-10)/15,self.depth[y,x])),dtype=torch.float32)
        self.keys = torch.floor(self.anchors/.04).long()
        self.projection = dict(voxel_indices=self.keys,surface_anchor_world=self.anchors,
            reset_voxel_indices=self.keys[:0], cleared_voxel_indices=self.keys[:0])
        self.p = torch.zeros((len(self.keys),20))
        self.p[:,4] = 1
        self.step = 0

    def observe(self, mode):
        self.step += 1
        frame = RGBDFrame(str(self.step), self.step*1_000_000, self.rgb, self.depth, self.K, np.eye(4))
        self.state.update(self.keys, self.p, frame.timestamp_ns, frame.frame_id, anchors=self.anchors)
        local = self.mask.copy()
        if mode == 'one':
            local[local>0] = 7
        elif mode == 'absent':
            local[:] = 0
        elif mode == 'swap':
            local[local>0] = 15-local[local>0]
        segments = [dict(frame_instance_id=l, dataset_label=10 if mode=='different' and l==8 else 5)
                    for l in (7,8)]
        out = self.track.update(frame, local, segments, self.projection, audit=True)
        ids = [v['global_id'] for v in out['associations'] if v['global_id']>0]
        assert len(ids) == len(set(ids))
        return out

    def reload(self):
        self.track = OnlineInstances.from_checkpoint(self.track.checkpoint(), self.state)
        if self.batched:
            install(self.track)


class TestSeparation(unittest.TestCase):
    def test_persistent_after_reload(self):
        outputs = []
        for batched in (False,True):
            f = Fixture(batched)
            for mode in ('one','one','one','two','swap'):
                f.observe(mode)
            self.assertEqual(f.track.next_id,2)
            f.reload()
            n = f.track.candidate_counts.sum().item()
            out = f.observe('two')
            self.assertEqual(out['created_ids'],[2])
            self.assertEqual(f.track.objects[2]['split_from'],1)
            self.assertEqual(f.track.candidate_counts.sum().item()-n,len(f.keys))
            self.assertEqual(f.track._support,{1:84,2:84})
            self.assertFalse(f.track.objects[2]['confirmed'])
            f.observe('swap')
            f.observe('two')
            f.reload()
            published = f.track.export()['instance_id']
            self.assertEqual(set(published),{1,2})
            outputs.append(published)
        np.testing.assert_array_equal(*outputs)

    def test_transient_disagreement_and_gap(self):
        f = Fixture(True)
        for mode in ['one']*3+['two','two','absent','swap','two']+['different']*4:
            f.observe(mode)
        self.assertEqual(f.track.next_id,2)
        self.assertEqual(set(f.track.export()['instance_id']),{1})
        f.observe('different')
        # After ten updates with no accepted mask, the tiny parent expires
        # but no cross-class child has been created and no vote has vanished.
        self.assertEqual(f.track.next_id,2)
        self.assertEqual(f.track._support,{1:168})
        self.assertEqual(set(f.track.export()['instance_id']),{0})

    def test_expiry_without_erasure(self):
        f = Fixture(True)
        for _ in range(3):
            f.observe('two')
        ids = f.track.export()['instance_id']
        self.assertEqual(set(ids),{1,2})
        for _ in range(9):
            f.observe('absent')
        self.assertEqual(set(f.track.export()['instance_id']),{1,2})
        f.observe('absent')
        self.assertEqual(set(f.track.export()['instance_id']),{0})
        slots, _ = f.state.addresses(f.keys)
        self.assertIsNone(_confirmed_classes(f.track, slots[:,None]))
        self.assertEqual(f.track._support,{1:84,2:84})
        f.observe('swap')
        np.testing.assert_array_equal(ids,f.track.export()['instance_id'])
        self.assertEqual(f.track.next_id,3)

    def test_persistent_small_objects(self):
        f = Fixture(False)
        for _ in range(10):
            f.observe('two')
        for _ in range(30):
            f.observe('absent')
        self.assertEqual(set(f.track.export()['instance_id']),{1,2})


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
