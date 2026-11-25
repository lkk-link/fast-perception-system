"""Build one isolated adapter using the verified native build's exact toolchain."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parent
    build = root/'variants/unified/build/nvblox-python'
    source = root/'variants/unified/src/nvblox'
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    assert revision == '7f4d5de40102d921460030f915a9a8deb48e35d8', revision
    original_library = build/'nvblox_torch/cpp/libpy_nvblox.so'
    protected = [original_library, root/'env-unified.sh', source/'nvblox_torch/cpp/src/py_mapper.cu']
    before = {str(p): sha(p) for p in protected}
    entries = json.loads((build/'compile_commands.json').read_text())
    entry = next(x for x in entries if Path(x['file']).name == 'py_mapper.cu')
    compile_command = shlex.split(entry['command'])
    compile_command[compile_command.index('-o')+1] = str(directory/'cache_adapter.cu.o')
    compile_command[compile_command.index(entry['file'])] = str(directory/'cache_adapter.cu')
    if '-MF' in compile_command:
        compile_command[compile_command.index('-MF')+1] = str(directory/'cache_adapter.cu.o.d')
    if '-MT' in compile_command:
        compile_command[compile_command.index('-MT')+1] = str(directory/'cache_adapter.cu.o')
    line = subprocess.check_output(['ninja', '-C', str(build), '-t', 'commands', 'py_nvblox'], text=True).splitlines()[-1]
    # Reuse original link flags/libraries, never original objects or output.
    link_command = shlex.split(line)
    link_command = link_command[link_command.index('/usr/bin/c++'):]
    if '&&' in link_command: link_command = link_command[:link_command.index('&&')]
    link_command = [x for x in link_command if not x.endswith('.o')]
    link_command.insert(1, str(directory/'cache_adapter.cu.o'))
    link_command[link_command.index('-o')+1] = str(directory/'libfast_perception_online.so')
    link_command = [x.replace('soname,libpy_nvblox.so', 'soname,libfast_perception_online.so') for x in link_command]
    link_command.append(str(original_library))
    headers = [source/'nvblox_torch/cpp/include/nvblox_torch/py_mapper.h',
               source/'nvblox/include/nvblox/mapper/mapper.h',
               source/'nvblox/include/nvblox/integrators/view_calculator.h']
    manifest = dict(base_revision=revision, torch=torch.__version__, torch_cuda=torch.version.cuda,
                    cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI,
                    source_sha256=sha(directory/'cache_adapter.cu'),
                    headers={str(p): sha(p) for p in headers}, protected_before=before,
                    compile_command=compile_command, link_command=link_command,
                    working_directory=str(build), started_unix=time.time())
    (directory/'build_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    try:
        with (directory/'build.log').open('w') as log:
            for command in [compile_command, link_command]:
                log.write(shlex.join(command)+'\n'); log.flush()
                subprocess.run(command, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest['library_sha256'] = sha(directory/'libfast_perception_online.so')
        manifest['success'] = True
    finally:
        manifest['protected_after'] = {str(p): sha(p) for p in protected}
        manifest['elapsed_seconds'] = time.time()-manifest['started_unix']
        (directory/'build_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        assert manifest['protected_after'] == before, 'Original files changed'
    print(json.dumps({k: manifest[k] for k in ['success', 'elapsed_seconds', 'library_sha256']}))


if __name__ == '__main__':
    main()
