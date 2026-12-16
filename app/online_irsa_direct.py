"""Same IRSA frame contract in-process, without the IPC or a second environment."""
import contextlib
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

from online_irsa import ROOT


def input_binding(frame):
    """Match the original mmap's input SHA, including its zero alignment padding."""
    digest, offset = hashlib.sha256(), 0
    for key in ['rgb', 'depth_m', 'rgb_valid', 'K', 'T_map_camera']:
        value = np.asarray(getattr(frame, key))
        if not value.flags.c_contiguous:
            raise ValueError('Frame inputs must be contiguous: '+key)
        padding = (-offset) % 64
        digest.update(bytes(padding))
        digest.update(memoryview(value).cast('B'))
        offset += padding+value.nbytes
    digest.update(bytes((-offset) % 64))
    return digest.hexdigest()


class IRSADirect:
    def __init__(self, run, shape=(480, 640), root=ROOT, *, instances=False, probe_k300=False):
        import torch
        from irsa_frame import IRSAFrameModel

        self.torch, self.root, self.run = torch, Path(root), Path(run).resolve()
        if not self.run.is_relative_to(self.root/'runs'):
            raise ValueError('IRSA outputs must stay in personal runs')
        self.shape, self.sequence = tuple(shape), 0
        self.instances_enabled, self.instance_output = bool(instances), None
        self.exit_code, self.forced_termination = None, False
        self.device = torch.cuda.current_device()
        self.rng_state, self.feature_capture, self.model = None, None, None
        self.k300 = None
        self.log = (self.run/'irsa_direct.log').open('x')
        started = time.perf_counter()
        try:
            with self._isolated_rng(), contextlib.redirect_stdout(self.log):
                self.model = IRSAFrameModel(self.root)
                if probe_k300:
                    self.enable_k300()
                self.model_files = self.model.model_files
                if self.instances_enabled:
                    from online_instance_features import InstanceFeatureCapture
                    self.feature_capture = InstanceFeatureCapture(self.model)
            model = self.model
            assert model.epoch == 14 and model.attention_progress == 14/25 and not model.model.training
            from nicr_scene_analysis_datasets import ScanNet
            classes = [{'channel': i-1, 'dataset_label': i,
                'benchmark_id': int(ScanNet.SEMANTIC_CLASSES_20_MAPPING_TO_BENCHMARK[i]),
                'name': label.class_name, 'is_thing': bool(label.is_thing),
                'color': [int(c) for c in label.color]}
                for i, label in enumerate(model.config.semantic_label_list) if i]
            assert len(classes) == 20
            self.metadata = {'ready': True, 'torch': torch.__version__, 'python': sys.version,
                'seed': 0, 'attention_progress': model.attention_progress, 'epoch': model.epoch,
                'classes': classes, 'weights': str(model.weights), 'model_files': self.model_files,
                'load_seconds': time.perf_counter()-started,
                'instances_enabled': self.instances_enabled,
                'descriptor_source': self.feature_capture.metadata if self.feature_capture else None,
                'tf32': {'matmul': torch.backends.cuda.matmul.allow_tf32,
                         'cudnn': torch.backends.cudnn.allow_tf32},
                'execution': 'single_process',
                'rng_isolation': 'Per-IRSA CPU/CUDA and NumPy states; original seed and draw sequence retained'}
        except BaseException:
            self.close()
            raise

    def enable_k300(self):
        from probe_k300 import ProbeK300
        if self.k300 is None:
            self.k300 = ProbeK300(self.model.model)

    @contextlib.contextmanager
    def _isolated_rng(self):
        torch = self.torch
        outside_numpy = np.random.get_state()
        # ponytail: one serial caller; separate RNG states replace a separate process.
        with torch.random.fork_rng(devices=[self.device]):
            try:
                if self.rng_state is None:
                    torch.random.default_generator.manual_seed(0)
                    torch.cuda.manual_seed(0)
                    np.random.seed(0)
                else:
                    cpu, cuda, numpy = self.rng_state
                    torch.set_rng_state(cpu)
                    torch.cuda.set_rng_state(cuda, self.device)
                    np.random.set_state(numpy)
                yield
            finally:
                self.rng_state = (torch.get_rng_state(), torch.cuda.get_rng_state(self.device),
                                  np.random.get_state())
                np.random.set_state(outside_numpy)

    def predict(self, frame, *, amr=None):
        torch = self.torch
        if self.exit_code is not None:
            raise RuntimeError('IRSA adapter is closed')
        if frame.depth_m.shape != self.shape:
            raise ValueError('Frame dimensions changed')
        message = {'sequence': self.sequence, 'frame_id': frame.frame_id,
                   'timestamp_ns': frame.timestamp_ns, 'input_sha256': input_binding(frame)}
        started = time.perf_counter()
        with self._isolated_rng(), contextlib.redirect_stdout(self.log):
            batch = self.model.prepare(frame)
            capture = self.feature_capture
            if capture is not None:
                capture.begin(frame, batch)
            torch.cuda.synchronize()
            tick = time.perf_counter()
            if amr is None:
                predicted = self.model.predict(batch)
            else:
                # The asynchronous probe was queued before frame preparation.
                # Its three host values are now ready, with no extra fence.
                hw = amr.choose()
                message.update(inference_hw=hw, evidence_weight=amr.weight)
                self.metadata['mc_amr'] = amr.summary()
                predicted = self.model.predict(batch, inference_hw=hw)
            timer = getattr(self, 'stage_timer', None)
            if timer is not None:
                timer.mark(4)
            torch.cuda.synchronize()
            model_s = time.perf_counter()-tick
            probability = predicted['token_semantic_dense_softmax_scores_fullres']
            valid = predicted['token_semantic_dense_valid_fullres']
            assert tuple(probability.shape) == (1, 20, *self.shape)
            assert tuple(valid.shape) == (1, *self.shape)
            probability_out = probability[0].cpu().numpy()
            valid_out = valid[0].cpu().numpy()
            instance_reply = {}
            if capture is not None:
                mask, segments, descriptors = capture.finish(predicted, valid[0], frame)
                things = {int(s['frame_instance_id']): s for s in segments if s['is_thing']}
                if set(np.unique(mask)) - {0} != {i for i, s in things.items() if s['valid_pixels'] > 0}:
                    raise RuntimeError('Frame instance mask differs from its segment table')
                for identifier, value in descriptors.items():
                    if not np.isfinite(value).all() or abs(float(np.linalg.norm(value))-1) > 2e-5:
                        raise RuntimeError('Invalid appearance descriptor for instance '+str(identifier))
                self.instance_output = {'frame_instance_id': mask, 'segments': segments,
                    'descriptors': descriptors, 'descriptor_source': dict(self.metadata['descriptor_source']),
                    'frame_id': frame.frame_id, 'timestamp_ns': frame.timestamp_ns,
                    'input_sha256': message['input_sha256']}
                instance_reply = {'segments': segments, 'encoder_forward_calls': capture.calls,
                                  'descriptor_count': len(descriptors)}
            torch.cuda.synchronize()
        reply = {**message, 'model_seconds': model_s,
                 'worker_seconds': time.perf_counter()-started, **instance_reply}
        self.sequence += 1
        return probability_out, valid_out, reply

    def close(self):
        if getattr(self, 'k300', None) is not None:
            self.k300.close()
            self.k300 = None
        if self.feature_capture is not None:
            self.feature_capture.close()
            self.feature_capture = None
        self.instance_output, self.model = None, None
        self.log.close()
        self.exit_code = 0


def check_input_binding():
    """Independent original mmap layout check, without needing a GPU/model."""
    from types import SimpleNamespace
    from online_irsa import arrays
    for h, w in [(2, 3), (480, 640)]:
        _, size, end = arrays(None, h, w)
        memory = bytearray(size)
        views, _, _ = arrays(memory, h, w)
        inputs = ['rgb', 'depth_m', 'rgb_valid', 'K', 'T_map_camera']
        for index, key in enumerate(inputs):
            views[key].fill(index+1)
        frame = SimpleNamespace(**{key: views[key] for key in inputs})
        expected = hashlib.sha256(memoryview(memory)[:end]).hexdigest()
        assert input_binding(frame) == expected
        views['class_probability'].fill(42)
        assert input_binding(frame) == expected
        frame.K[0, 0] += 1
        assert input_binding(frame) != expected
    print('IRSA_DIRECT_INPUT_BINDING_OK')


if __name__ == '__main__':
    if sys.argv[1:] != ['--check-input']:
        raise SystemExit('Use --check-input, or import IRSADirect')
    check_input_binding()
