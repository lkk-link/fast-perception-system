"""Build a separate feature-pool adapter with the existing unified toolchain.

Every attempt retains its commands, compiler versions, logs and artifacts in a
new private subdirectory. Original sources, libraries and environments are read
only. The public adapter library is created only after a successful link.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import torch

REVISION = '7f4d5de40102d921460030f915a9a8deb48e35d8'
LIBRARY = 'libfast_perception_feature_pool.so'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''): h.update(block)
    return h.hexdigest()


def record(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parent
    if Path(sys.executable).parent.parent.resolve() != (root/'env-unified').resolve():
        raise RuntimeError('Use the existing env-unified/bin/python')
    build = root/'variants/unified/build/nvblox-python'
    source = root/'variants/unified/src/nvblox'
    library = directory/LIBRARY
    if library.exists():
        raise FileExistsError('Existing adapter is preserved; use its recorded build or a new adapter directory')
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise RuntimeError('Unexpected native source revision: '+revision)
    original_library = build/'nvblox_torch/cpp/libpy_nvblox.so'
    headers = [source/name for name in [
        'nvblox_torch/cpp/include/nvblox_torch/py_mapper.h',
        'nvblox_torch/cpp/src/py_mapper.cu',
        'nvblox_torch/cpp/src/py_layer.cpp',
        'nvblox/include/nvblox/mapper/mapper.h',
        'nvblox/include/nvblox/map/layer.h',
        'nvblox/include/nvblox/map/internal/impl/layer_impl.h',
        'nvblox/include/nvblox/map/internal/impl/block_memory_pool_impl.h',
        'nvblox/include/nvblox/gpu_hash/internal/cuda/impl/gpu_hash_interface_impl.cuh']]
    protected = [original_library, root/'env-unified.sh',
                 root/'native_online_adapter/libfast_perception_online.so', *headers]
    before = {str(path): sha(path) for path in protected}
    attempt = directory/('build_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'))
    attempt.mkdir()
    snapshot = attempt/'feature_pool_adapter.cu'
    snapshot.write_bytes((directory/snapshot.name).read_bytes())
    object_file, linked_library = attempt/'feature_pool_adapter.cu.o', attempt/LIBRARY
    entries = json.loads((build/'compile_commands.json').read_text())
    entry = next(item for item in entries if Path(item['file']).name == 'py_mapper.cu')
    compile_command = shlex.split(entry['command'])
    compile_command[compile_command.index('-o')+1] = str(object_file)
    compile_command[compile_command.index(entry['file'])] = str(snapshot)
    for flag, value in [('-MF', str(object_file)+'.d'), ('-MT', str(object_file))]:
        if flag in compile_command:
            compile_command[compile_command.index(flag)+1] = value
    line = subprocess.check_output(['ninja', '-C', str(build), '-t', 'commands', 'py_nvblox'], text=True).splitlines()[-1]
    link_command = shlex.split(line)
    link_command = link_command[link_command.index('/usr/bin/c++'):]
    if '&&' in link_command: link_command = link_command[:link_command.index('&&')]
    link_command = [part for part in link_command if not part.endswith('.o')]
    link_command.insert(1, str(object_file))
    link_command[link_command.index('-o')+1] = str(linked_library)
    link_command = [part.replace('soname,libpy_nvblox.so', 'soname,'+LIBRARY) for part in link_command]
    link_command.append(str(original_library))
    versions = {'cuda_compiler': subprocess.check_output([compile_command[0], '--version'], text=True),
                'host_compiler': subprocess.check_output(['/usr/bin/c++', '--version'], text=True),
                'ninja': subprocess.check_output(['ninja', '--version'], text=True)}
    manifest = {'started_utc': datetime.now(timezone.utc).isoformat(), 'argv': sys.argv,
        'base_revision': revision, 'source_git_status_before': subprocess.check_output(
            ['git', '-C', str(source), 'status', '--porcelain'], text=True),
        'torch': torch.__version__, 'python': sys.version, 'torch_cuda': torch.version.cuda,
        'cxx11_abi': torch._C._GLIBCXX_USE_CXX11_ABI, 'compiler_versions': versions,
        'source_sha256': sha(snapshot), 'build_script_sha256': sha(__file__),
        'protected_before': before, 'compile_command': compile_command, 'link_command': link_command,
        'working_directory': str(build), 'attempt_directory': str(attempt), 'success': False,
        'semantics': 'Return all scratch FeatureLayer blocks via native clearBlocksAsync, then preserve caller original layer.clear; no model/integrator/threshold changes',
        'ordering': 'Caller preserves existing GPU barriers and runs original layer.clear before subsequent feature insertion/query; pending removal cache intentionally not flushed',
        'rollback': 'Unload this adapter by restarting the process and disable the new per-frame recycle call; original native libraries/sources/environments are untouched.'}
    manifest_file = attempt/'build_manifest.json'
    record(manifest_file, manifest)
    started = time.perf_counter()
    try:
        with (attempt/'build.log').open('x', encoding='utf-8') as log:
            for name, command in [('compile', compile_command), ('link', link_command)]:
                log.write(shlex.join(command)+'\n'); log.flush()
                result = subprocess.run(command, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=False)
                manifest[name+'_exit_code'] = result.returncode
                record(manifest_file, manifest)
                result.check_returncode()
        if library.exists(): raise FileExistsError('Adapter output appeared during build; not overwritten')
        with linked_library.open('rb') as incoming, library.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=4*1024**2)
        manifest.update(success=True, library_path=str(library), library_sha256=sha(library),
                        object_sha256=sha(object_file))
    finally:
        manifest['protected_after'] = {str(path): sha(path) for path in protected}
        manifest['source_git_status_after'] = subprocess.check_output(
            ['git', '-C', str(source), 'status', '--porcelain'], text=True)
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        manifest['elapsed_seconds'] = time.perf_counter()-started
        record(manifest_file, manifest)
        if manifest['protected_after'] != before or manifest['source_git_status_after'] != manifest['source_git_status_before']:
            raise RuntimeError('Original protected native source/library changed')
    record(directory/'build_manifest.json', manifest)
    print(json.dumps({'success': manifest['success'], 'library': str(library),
        'library_sha256': manifest['library_sha256'], 'manifest': str(manifest_file),
        'elapsed_seconds': manifest['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
