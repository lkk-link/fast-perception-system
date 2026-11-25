"""Persistent IRSA process with one reusable mmap frame, retaining both working envs."""
import argparse
import contextlib
import hashlib
import json
import mmap
import os
from pathlib import Path
import select
import subprocess
import sys
import time
import traceback

import numpy as np

from project_paths import ROOT
INSTANCE_CAPACITY, DESCRIPTOR_DIM = 256, 1024


def arrays(memory, h, w, instances=False):
    offset, views, input_end = 0, {}, 0
    fields = [('rgb', np.uint8, (h, w, 3)), ('depth_m', np.float32, (h, w)),
              ('rgb_valid', np.bool_, (h, w)), ('K', np.float32, (3, 3)),
              ('T_map_camera', np.float32, (4, 4)),
              ('class_probability', np.float32, (20, h, w)), ('semantic_valid', np.bool_, (h, w))]
    if instances:
        fields += [('frame_instance_id', np.uint16, (h, w)),
                   ('instance_descriptor', np.float32, (INSTANCE_CAPACITY, DESCRIPTOR_DIM)),
                   ('descriptor_valid', np.bool_, (INSTANCE_CAPACITY,))]
    for name, dtype, shape in fields:
        offset = (offset+63)//64*64
        if name == 'class_probability': input_end = offset
        if memory is not None: views[name] = np.ndarray(shape, dtype=dtype, buffer=memory, offset=offset)
        offset += int(np.prod(shape))*np.dtype(dtype).itemsize
    return views, offset, input_end


class IRSAProcess:
    def __init__(self, run, shape=(480, 640), root=ROOT, *, instances=False, python=None):
        self.root, self.run, self.shape = Path(root), Path(run), tuple(shape)
        self.run = self.run.resolve()
        if not self.run.is_relative_to(self.root/'runs'): raise ValueError('IPC must stay in personal runs')
        self.sequence = 0
        self.instances_enabled, self.instance_output = bool(instances), None
        self.exit_code, self.forced_termination = None, False
        _, size, self.input_end = arrays(None, *self.shape, self.instances_enabled)
        self.file = (self.run/'irsa_ipc.bin').open('x+b'); self.file.truncate(size)
        self.memory = mmap.mmap(self.file.fileno(), size)
        self.views, _, _ = arrays(self.memory, *self.shape, self.instances_enabled)
        self.stderr = (self.run/'irsa_worker.log').open('w')
        env = dict(os.environ, HF_HOME=str(self.root/'cache/huggingface'),
                   HF_HUB_CACHE=str(self.root/'cache/huggingface/hub'))
        command = [str(python or self.root/'env-irsa/bin/python'), '-u', str(Path(__file__).resolve()),
            '--worker', '--ipc', str(self.run/'irsa_ipc.bin'), '--height', str(self.shape[0]),
            '--width', str(self.shape[1])]
        if self.instances_enabled: command.append('--instances')
        self.process = subprocess.Popen(command, cwd=self.root, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.stderr, text=True, bufsize=1)
        try:
            self.metadata = self._read(180)
            if not self.metadata.get('ready'): raise RuntimeError('IRSA worker did not become ready')
        except Exception:
            self.close(); raise

    def _read(self, timeout):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            raise TimeoutError('IRSA worker timeout; see irsa_worker.log')
        line = self.process.stdout.readline()
        if not line: raise RuntimeError('IRSA worker exited; see irsa_worker.log')
        value = json.loads(line)
        if 'error' in value: raise RuntimeError(value['error'])
        return value

    def predict(self, frame):
        if frame.depth_m.shape != self.shape: raise ValueError('Frame dimensions changed')
        for key in ['rgb', 'depth_m', 'rgb_valid', 'K', 'T_map_camera']:
            np.copyto(self.views[key], np.asarray(getattr(frame, key)), casting='no')
        binding = hashlib.sha256(memoryview(self.memory)[:self.input_end]).hexdigest()
        message = {'sequence': self.sequence, 'frame_id': frame.frame_id,
                   'timestamp_ns': frame.timestamp_ns, 'input_sha256': binding}
        self.process.stdin.write(json.dumps(message)+'\n'); self.process.stdin.flush()
        reply = self._read(90)
        if any(reply.get(k) != v for k, v in message.items()): raise RuntimeError('IRSA frame pairing differs')
        if self.instances_enabled:
            if reply.get('encoder_forward_calls') != 1 or 'segments' not in reply:
                raise RuntimeError('Instance output lacks a single-forward frame binding')
            ids = self.views['frame_instance_id']
            segments = reply['segments']
            things = {int(s['frame_instance_id']): s for s in segments if s['is_thing']}
            if set(np.unique(ids)) - {0} != {i for i, s in things.items() if s['valid_pixels'] > 0}:
                raise RuntimeError('Frame instance mask differs from its segment table')
            valid_rows = self.views['descriptor_valid']
            descriptors = {i: self.views['instance_descriptor'][i-1] for i in things if valid_rows[i-1]}
            for i, value in descriptors.items():
                if not np.isfinite(value).all() or abs(float(np.linalg.norm(value))-1) > 2e-5:
                    raise RuntimeError('Invalid appearance descriptor for instance '+str(i))
            self.instance_output = {'frame_instance_id': ids, 'segments': segments,
                'descriptors': descriptors, 'descriptor_source': self.metadata['descriptor_source'],
                'frame_id': frame.frame_id, 'timestamp_ns': frame.timestamp_ns,
                'input_sha256': binding}
        self.sequence += 1
        # ponytail: views live until the next predict; the caller consumes them before advancing.
        return self.views['class_probability'], self.views['semantic_valid'], reply

    def close(self):
        process = getattr(self, 'process', None)
        if process is not None and process.poll() is None:
            try:
                process.stdin.write('{"stop":true}\n'); process.stdin.flush(); process.wait(timeout=15)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.forced_termination = True
                process.terminate(); process.wait(timeout=10)
        if hasattr(self, 'stderr'): self.stderr.close()
        self.instance_output = None
        if hasattr(self, 'views'): self.views.clear()
        if hasattr(self, 'memory'): self.memory.close()
        if hasattr(self, 'file'): self.file.close()
        if process is not None: self.exit_code = process.returncode
        if process is not None and process.returncode not in (None, 0):
            raise RuntimeError(f'IRSA worker exit {process.returncode}; see irsa_worker.log')


def worker(args):
    from irsa_frame import IRSAFrameModel, normalize_semantic_scores
    from rgbd_frame import RGBDFrame
    import torch
    if not args.ipc.resolve().is_relative_to(ROOT/'runs'): raise ValueError('IPC outside personal runs')
    _, size, input_end = arrays(None, args.height, args.width, args.instances)
    assert args.ipc.stat().st_size == size
    with args.ipc.open('r+b') as f, mmap.mmap(f.fileno(), size) as memory:
        views, _, _ = arrays(memory, args.height, args.width, args.instances)
        torch.manual_seed(0); np.random.seed(0)
        start = time.perf_counter()
        with contextlib.redirect_stdout(sys.stderr): model = IRSAFrameModel(ROOT)
        feature_capture = None
        if args.instances:
            from online_instance_features import InstanceFeatureCapture
            feature_capture = InstanceFeatureCapture(model)
        assert model.epoch == 14 and model.attention_progress == 14/25 and not model.model.training
        from nicr_scene_analysis_datasets import ScanNet
        classes = [{'channel': i-1, 'dataset_label': i,
                    'benchmark_id': int(ScanNet.SEMANTIC_CLASSES_20_MAPPING_TO_BENCHMARK[i]),
                    'name': label.class_name, 'is_thing': bool(label.is_thing), 'color': [int(c) for c in label.color]}
                   for i, label in enumerate(model.config.semantic_label_list) if i]
        assert len(classes) == 20
        print(json.dumps({'ready': True, 'torch': torch.__version__, 'python': sys.version,
            'seed': 0, 'attention_progress': model.attention_progress, 'epoch': model.epoch,
            'classes': classes, 'weights': str(model.weights), 'model_files': model.model_files, 'load_seconds': time.perf_counter()-start,
            'instances_enabled': args.instances,
            'descriptor_source': feature_capture.metadata if feature_capture else None,
            'tf32': {'matmul': torch.backends.cuda.matmul.allow_tf32, 'cudnn': torch.backends.cudnn.allow_tf32}}), flush=True)
        sequence = 0
        for line in sys.stdin:
            message = json.loads(line)
            if message.get('stop'): break
            assert message['sequence'] == sequence
            assert hashlib.sha256(memoryview(memory)[:input_end]).hexdigest() == message['input_sha256']
            frame = RGBDFrame(message['frame_id'], message['timestamp_ns'], views['rgb'], views['depth_m'],
                              views['K'], views['T_map_camera'], views['rgb_valid'])
            started = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                batch = model.prepare(frame)
                if feature_capture is not None: feature_capture.begin(frame, batch)
                torch.cuda.synchronize(); tick = time.perf_counter()
                predicted = model.predict(batch)
                torch.cuda.synchronize(); model_s = time.perf_counter()-tick
                probability, valid = normalize_semantic_scores(predicted['token_semantic_dense_softmax_scores_fullres'])
                assert tuple(probability.shape) == (1, 20, args.height, args.width)
                if not torch.equal(predicted['token_semantic_dense_idx_fullres'][0][valid[0]],
                                   probability[0].argmax(0)[valid[0]]):
                    raise RuntimeError('IRSA semantic index and complete probabilities differ')
                views['class_probability'][:] = probability[0].cpu().numpy()
                views['semantic_valid'][:] = valid[0].cpu().numpy()
                instance_reply = {}
                if feature_capture is not None:
                    mask, segments, descriptors = feature_capture.finish(predicted, valid[0], frame)
                    views['frame_instance_id'][:] = mask
                    views['instance_descriptor'].fill(0)
                    views['descriptor_valid'].fill(False)
                    for identifier, value in descriptors.items():
                        views['instance_descriptor'][identifier-1] = value
                        views['descriptor_valid'][identifier-1] = True
                    instance_reply = {'segments': segments, 'encoder_forward_calls': feature_capture.calls,
                        'descriptor_count': len(descriptors)}
                torch.cuda.synchronize()
            print(json.dumps({**message, 'model_seconds': model_s,
                              'worker_seconds': time.perf_counter()-started, **instance_reply}), flush=True)
            sequence += 1
            del batch, predicted, probability, valid
        views.clear()
        if feature_capture is not None: feature_capture.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--ipc', type=Path, required=True)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--instances', action='store_true')
    args = parser.parse_args()
    if not args.worker: parser.error('Use worker mode or import IRSAProcess')
    try: worker(args)
    except Exception:
        print(json.dumps({'error': traceback.format_exc()}), flush=True); raise
