"""Build an isolated rolling-radius operator from the verified nvblox command manifest."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


LIBRARY = 'libfast_perception_rolling.so'
BASE_REVISION = '7f4d5de40102d921460030f915a9a8deb48e35d8'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build_commands(base, source, obj, library):
    compile_command = base['compile_command'].copy()
    link_command = base['link_command'].copy()
    compile_input = compile_command.index('-c') + 1
    compile_output = compile_command.index('-o') + 1
    link_output = link_command.index('-o') + 1
    previous_obj = compile_command[compile_output]
    previous_library = Path(link_command[link_output]).name
    if (Path(compile_command[compile_input]).name != 'cache_adapter.cu'
            or previous_library != 'libfast_perception_online.so'
            or link_command.count(previous_obj) != 1):
        raise ValueError('Unexpected native cache adapter manifest')
    compile_command[compile_input] = str(source)
    compile_command[compile_output] = str(obj)
    if '-MF' in compile_command:
        compile_command[compile_command.index('-MF') + 1] = str(obj.with_suffix('.o.d'))
    if '-MT' in compile_command:
        compile_command[compile_command.index('-MT') + 1] = str(obj)
    link_command[link_command.index(previous_obj)] = str(obj)
    link_command[link_output] = str(library)
    soname = link_command.index('-Wl,-soname,' + previous_library)
    link_command[soname] = '-Wl,-soname,' + library.name
    return compile_command, link_command


def build(project, output):
    online_library = 'libfast_perception_online.so'
    original = project / 'variants/unified/native_online_adapter' / online_library
    if not original.is_file():
        original = project / 'native_online_adapter' / online_library
    base_manifest = original.with_name('build_manifest.json')
    base = json.loads(base_manifest.read_text(encoding='utf-8'))
    if base.get('success') is not True or base.get('base_revision') != BASE_REVISION:
        raise ValueError('Expected a successful unified adapter manifest at the pinned nvblox revision')
    cwd = project / 'variants/unified/build/nvblox-python'
    binding = cwd / 'nvblox_torch/cpp/libpy_nvblox.so'
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    protected = (base_manifest, binding, original)
    before = {str(path): sha(path) for path in protected}
    binding_sha = base.get('binding_sha256')
    protected_binding_sha = base.get('protected_before', {}).get(str(binding))
    if binding_sha and protected_binding_sha and binding_sha != protected_binding_sha:
        raise ValueError('Conflicting binding hashes in the online adapter manifest')
    if (before[str(binding)] != (binding_sha or protected_binding_sha)
            or before[str(original)] != base.get('library_sha256')):
        raise ValueError('Installed unified libraries differ from their recorded builds')
    if str(binding) not in base['link_command']:
        raise ValueError('Manifest links a binding outside the requested project')

    output.parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='rolling_radius_build_', dir=output.parent))
    source = Path(__file__).resolve().with_name('rolling_radius.cu')
    library = attempt / output.name
    commands = build_commands(base, source, attempt / 'rolling_radius.cu.o', library)
    manifest = {'base_revision': BASE_REVISION, 'cwd': str(cwd), 'source_sha256': sha(source),
                'protected_before': before, 'compile_command': commands[0], 'link_command': commands[1],
                'started_utc': datetime.now(timezone.utc).isoformat(), 'success': False}
    try:
        with (attempt / 'build.log').open('x', encoding='utf-8') as log:
            for command in commands:
                log.write(shlex.join(command) + '\n')
                log.flush()
                subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest['protected_after'] = {str(path): sha(path) for path in protected}
        if manifest['protected_after'] != before:
            raise RuntimeError('Unified libraries or manifest changed during the build')
        digest = sha(library)
        os.link(library, output)
        manifest.update(success=True, library=str(output), library_sha256=digest)
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (attempt / 'build_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', nargs='?', type=Path, metavar='RUNTIME_ROOT',
                        default=Path(os.environ.get('FAST_PERCEPTION_ROOT') or Path(__file__).resolve().parents[1]),
                        help='Runtime root (defaults to FAST_PERCEPTION_ROOT or the repository root)')
    parser.add_argument('--output', type=Path, help='New output file (defaults to RUNTIME_ROOT/native_rolling_adapter)')
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    output = args.output.expanduser().absolute() if args.output else project / 'native_rolling_adapter' / LIBRARY
    build(project, output)
