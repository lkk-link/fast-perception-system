"""Mandatory environment audit, isolated from the suite and the inference processes."""
import contextlib
import importlib.util
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from orin_guard import kernel_tail, memory
from orin_records import PROFILE, REPO, save, sha

BASE = 'ba22786b1f6dcbe630814d38971331ebfb847553'
PROFILE_HASH = 'ff506e15f9a68bea5e0b2da1c890fffbfe3bd46552d360a837312a75d9f0e5e0'
LOCK_HASH = '4c730eeb4fd29dffab5d5be785cf391e34c2dbbbda26dae51d213c80d7d84508'


def command(*args):
    try:
        p = subprocess.run(args, cwd=REPO, text=True, errors='replace', timeout=15,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return dict(code=p.returncode, output=p.stdout.strip(), error=p.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(code=-1, output='', error=str(exc))


def environment(output):
    commit = command('git', 'rev-parse', 'HEAD')
    changes = command('git', '--no-optional-locks', 'status', '--porcelain', '--untracked-files=normal')
    release = Path('/etc/nv_tegra_release')
    info = dict(base=BASE, epoch_ns=time.time_ns(), commit=commit['output'] or None,
                git_dirty=bool(changes['output']) if not changes['code'] else None,
                git_status=changes, git_error=commit['error'], python=sys.version,
                platform=platform.platform(), machine=platform.machine(),
                config_sha256=sha(PROFILE), model_lock_sha256=sha(REPO / 'model-lock.json'),
                disk=shutil.disk_usage(output)._asdict(),
                l4t=release.read_text(errors='replace').strip() if release.exists() else None)
    for key, args in dict(jetpack=['dpkg-query', '-W', 'nvidia-jetpack'],
                          l4t_core=['dpkg-query', '-W', 'nvidia-l4t-core'],
                          tensorrt=['dpkg-query', '-W', 'libnvinfer*'],
                          cuda_toolkit=['nvcc', '--version'], nvpmodel=['nvpmodel', '-q', '--verbose'],
                          clocks=['jetson_clocks', '--show']).items():
        info[key] = command(*args)
    try:
        info['meminfo_mib'] = memory()
    except (OSError, KeyError) as exc:
        info['meminfo_error'] = str(exc)
    return info


def verify_v3():
    """Exercise live defaults for many low streaks without constructing a network."""
    from mc_amr import MCAMR
    from map_cube import VOXEL_SIZE_M
    plan = MCAMR('cpu')
    if (plan.mode != 'map_certified' or plan.low_hw != (320, 416) or
            (plan.EARN, plan.COST, plan.MAX_GAP) != (6, 25, 8) or VOXEL_SIZE_M != .04):
        raise ValueError('Expected T127 map_certified/320x416/6:25/gap8/4cm')
    plan.probe.result.zero_()
    for i in range(100):
        hw = plan.choose()
        if hw not in ((480, 640), (320, 416)) or (not i and hw != (480, 640)):
            raise ValueError(f'Unexpected v3 canvas: {hw}')
        if plan.weight != (2. if hw == (480, 640) else 1.):
            raise ValueError(f'MC-AMR v3 weight/decay mismatch at {i}: {plan.weight}')
    if plan.high != 24:
        raise ValueError('MC-AMR v3 budget mismatch')
    return dict(mode=plan.mode, low_res='320x416', low=1., high=2., decay=False, native_per_100=plan.high)


def architectures(text, target='87'):
    found = set(re.findall(r'\b(?:sm|compute)_(\d+)[a-z]?\b', text))
    if found and target not in found:
        raise ValueError(f'incompatible CUDA extension {sorted(found)}; expected sm_{target}')
    return sorted(found)


def inspect_library(path):
    with path.open('rb') as file:
        header = file.read(20)
    if header[:4] != b'\x7fELF' or int.from_bytes(header[18:20], 'little') != 183:
        raise ValueError(f'Not an AArch64 ELF: {path}')
    # Host-only shims may have no CUDA image. Inspect both embedded code forms.
    reports = [command('cuobjdump', option, str(path)) for option in ('--list-elf', '--list-ptx')]
    for result in reports:
        if result['code'] and 'does not contain' not in result['error'].lower():
            raise ValueError(f"cuobjdump {path}: {result['error']}")
    arch = architectures(' '.join(x['output'] + ' ' + x['error'] for x in reports))
    return dict(sha256=sha(path), cuda_arch=arch, contains_sm120='120' in arch)


def audit(folder, spec, report):
    """Return all independent failures so one trip can fix them together."""
    errors = []
    if report.get('config_sha256') != PROFILE_HASH or report.get('model_lock_sha256') != LOCK_HASH:
        errors.append('T127 profile.json or model-lock.json hash differs')
    if not report.get('l4t') or report.get('machine') != 'aarch64':
        errors.append('Expected Jetson L4T/aarch64')
    for key in ('nvpmodel', 'clocks'):
        if report[key]['code']:
            errors.append(f"{key}: {report[key]['error'] or report[key]['output']}")
    if not shutil.which('tegrastats'):
        errors.append('Missing tegrastats')
    try:
        (folder / 'dmesg_tail.log').write_text('\n'.join(kernel_tail()[-300:])+'\n', encoding='utf-8')
    except Exception as exc:
        errors.append(str(exc))
    if 'meminfo_mib' not in report:
        errors.append('MemAvailable unavailable')
    if report['disk']['free'] < 256*2**20:
        report['disk_warning'] = 'Less than 256 MiB free for results and tar'
    try:
        import torch
        report.update(torch=str(torch.__version__), torch_cuda=torch.version.cuda,
                      cuda_available=torch.cuda.is_available(), torch_arch=torch.cuda.get_arch_list())
        report['v3'] = verify_v3()
        if not report['cuda_available']:
            errors.append('torch.cuda.is_available() is False')
        else:
            report.update(device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()))
            if report['capability'] != [8, 7]:
                errors.append(f"Expected Orin sm_87, got {report['capability']}")
            if 'sm_120' in report['torch_arch'] and 'sm_87' not in report['torch_arch']:
                errors.append('sm_120 torch build without sm_87')
            # Check a real CUDA kernel separately from device enumeration.
            if (torch.ones(2, device='cuda') + 1).sum().item() != 4:
                errors.append('CUDA arithmetic failed')
    except Exception as exc:
        errors.append(f'torch/MC-AMR: {exc}')
    from project_paths import ROOT, online_adapter_path
    from refinement_config import ROLLING_LIBRARY
    from model_lock import verify_models
    for package in ('numpy', 'cv2', 'nvblox_torch', 'nicr_scene_analysis_datasets',
                    'nicr_mt_scene_analysis', 'timm', 'torchvision'):
        if importlib.util.find_spec(package) is None:
            errors.append(f'Missing {package}')
    for path in (ROOT/'src/IRSAFormer/irsaformer', ROOT/'models/irsaformer/irsaformer_panoptic_large_rgbd/model_args.txt'):
        if not path.exists():
            errors.append(f'Missing {path}')
    try:
        report['model_files'] = verify_models(ROOT)
    except Exception as exc:
        errors.append(str(exc))
    if spec['input']:
        try:
            from orin_worker import frames
            with contextlib.closing(frames(Path(spec['input']), False)) as stream:
                for i in range(spec['input_check']):
                    frame = next(stream, None)
                    if frame is None:
                        raise ValueError(f"Only {i}/{spec['input_check']} usable frames")
                    if not i:
                        report['first_frame'] = dict(id=frame.frame_id, timestamp_ns=frame.timestamp_ns)
                    report['inputs_checked'] = i + 1
                    del frame
        except Exception as exc:
            errors.append(f"RGB-D: {exc}")
    elif spec['suite'] != 'preflight':
        errors.append('Supply --input <clip.sens|input_received>')
    libs = [online_adapter_path(), ROOT/'native_feature_pool_adapter/libfast_perception_feature_pool.so',
            ROOT/'native_stream_adapter/libfast_perception_stream.so']
    if spec['rolling'] or spec['suite'] in ('p2', 'full', 'preflight'):
        libs.append(ROLLING_LIBRARY)
    build = ROOT / 'variants/unified/build/nvblox-python'
    native = [p for subdir in ('nvblox', 'nvblox_torch/cpp')
              for p in (build/subdir).glob('*.so*') if p.is_file()]
    binding = importlib.util.find_spec('nvblox_torch')
    if binding and binding.submodule_search_locations:
        for directory in binding.submodule_search_locations:
            native.extend(Path(directory).glob('*.so*'))
            native.extend((Path(directory)/'cpp').glob('*.so*'))
    report['extensions'] = {}
    for path in dict.fromkeys(p.resolve() for p in libs + native):
        try:
            report['extensions'][str(path)] = inspect_library(path)
        except Exception as exc:
            errors.append(f'{path}: {exc}')
    if report.get('cuda_available') and not errors:
        try:
            from run_sim_mapping import load_local_profile
            options = load_local_profile(PROFILE)
            if (options.amr_mode, options.low_res, options.background_refinement,
                    options.fine_geometry, options.batch_instance_evidence, options.tf32_irsa) != (
                    'map_certified', '320x416', False, False, True, True):
                raise ValueError('G1 profile defaults differ from T127')
            for path in libs:
                torch.ops.load_library(str(path))
            report['verified_v3'] = True
        except Exception as exc:
            errors.append(f'Profile/native import: {exc}')
    report['errors'] = errors
    save(folder / 'summary.json', report)
    if errors:
        raise RuntimeError(' | '.join(errors))
