"""Check this checkout, optional field01 input, and the actual deployed native libraries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_input(path):
    rows = (HERE / 'field01.sha256').read_text().splitlines()
    sequence = [r.split()[1] for r in rows]
    require(len(rows) == 194 and sequence[179] == '000216.npz', 'Invalid field01 list')
    actual = [p.name for p in sorted(path.glob('*.npz'), key=lambda p: int(p.stem))]
    require(actual == sequence, 'Expected the 194 ordered field01 input_received packets')
    for line in rows:
        expected, name = line.split()
        require(digest(path / name) == expected, 'Wrong field01 packet ' + name)
    print("FIELD01_OK 194 packets, 30 warmup, 150 measured, final packet 000216.npz")


def check_device(workstation_test):
    import torch
    sys.path[:0] = [str(CODE / 'app'), str(HERE / 'refinement')]
    from model_lock import verify_models
    from project_paths import ROOT, online_adapter_path
    from refinement_config import ROLLING_LIBRARY
    import stream_map_output as stream
    from surface_links import operator
    from fragment_links import links
    from protect_edges import protect
    require(Path(os.environ['FAST_PERCEPTION_ROOT']).resolve() == ROOT, 'Wrong asset root')
    target = ('x86_64', (12, 0)) if workstation_test else ('aarch64', (8, 7))
    require(torch.cuda.is_available(), 'Torch cannot use CUDA')
    require((platform.machine(), torch.cuda.get_device_capability()) == target, 'Wrong host or device')
    require(stream.protect is protect and stream.links is links, 'N8-P guard or links missing')
    for mod in ('stream_map_output', 'surface_links', 'online_instances', 'fragment_links',
                'instance_conflicts', 'protect_edges', 'panoptic_output'):
        file = Path(__import__(mod).__file__).resolve()
        require(file == CODE / 'app' / (mod + '.py'), 'Unexpected module ' + str(file))
    verified = verify_models(ROOT)
    print('MODELS_OK', sorted(verified))
    old = (online_adapter_path(), stream._LIBRARY, Path(ROLLING_LIBRARY))
    lib = CODE / 'native_n8_surface/libn8_surface.so'
    manifest = json.loads((lib.parent / 'build_manifest.json').read_bytes())
    require(manifest['source_sha256'] == digest(CODE / 'app/surface_links.cu') and
            manifest['library_sha256'] == digest(lib) and
            manifest['host'] == target[0] and manifest['gpu'] == 'sm_%d%d' % target[1] and
            manifest['workstation_test'] == workstation_test, 'Build mismatch')
    for f in (*old, lib):
        with f.open('rb') as reader:
            raw = reader.read(20)
        machine = 62 if workstation_test else 183
        require(raw[:6] == b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20], 'little') == machine,
                'Incompatible ELF ' + str(f))
        print('NATIVE', f.resolve(), digest(f))
    operator()
    print('N8P_LIBRARY_OK', target, torch.__version__, torch.version.cuda)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-dir', type=Path, help='Check historical field01 SHA-256 and frame order')
    p.add_argument('--device', action='store_true', help='Check the selected Jetson environment')
    p.add_argument('--workstation-test', action='store_true', help='5090 regression only')
    args = p.parse_args()
    require(sys.version_info >= (3, 11), 'Use the model Python with hashlib.file_digest (3.11+)')
    require(not sys.flags.optimize, 'Run without Python -O')
    require(not args.workstation_test or args.device, '--workstation-test requires --device')
    expected = json.loads((CODE / 'n8p_verified_inputs.json').read_bytes())
    changes = json.loads((CODE / 'delivery_changes.json').read_bytes())
    require(len(expected) == 82, 'Wrong source manifest')
    for name in ('app/online_mapping.py', 'app/online_semantic_state.py', 'app/online_instances.py',
                 'app/stream_map_output.py', 'app/surface_links.cu', 'app/protect_edges.py',
                 'app/fragment_links.py', 'app/panoptic_output.py', 'model-lock.json', 'tools/td_evaluate.py'):
        require(digest(CODE / name) == expected[name], 'Frozen file mismatch ' + name)
    for name, sha in changes['deployed'].items():
        require(digest(CODE / name) == sha, 'Checkout mismatch ' + name)
    profile = json.loads((HERE / 'profile.json').read_bytes())
    require(all(profile[k] for k in ('fp16_irsa', 'prune_irsa_aux', 'vectorize_irsa_panoptic'))
            and profile['resolution_policy'] == 'map_certified' and profile['low_res'] == '384x512'
            and not profile['background_refinement'] and not profile['fine_geometry'], 'Unexpected profile')
    print('N8P_SOURCE_OK', len(changes['deployed']))
    if args.input_dir:
        check_input(args.input_dir)
    if args.device:
        check_device(args.workstation_test)


if __name__ == '__main__':
    main()
