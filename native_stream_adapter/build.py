"""Build a separate read-only query operator using the verified unified adapter flags."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import torch


def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    directory = Path(__file__).resolve().parent
    root = directory.parent
    previous = root/'native_online_adapter'
    old = json.loads((previous/'build_manifest.json').read_text())
    build = root/'variants/unified/build/nvblox-python'
    library = directory/'libfast_perception_stream.so'
    assert not library.exists(), 'Preserve the already built query library'
    trial = directory/('build_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'))
    trial.mkdir()
    source, obj = directory/'stream_query.cu', trial/'stream_query.cu.o'
    compiler = [value.replace(str(previous/'cache_adapter.cu.o'), str(obj)).replace(
        str(previous/'cache_adapter.cu'), str(source)) for value in old['compile_command']]
    linker = [value.replace(str(previous/'cache_adapter.cu.o'), str(obj)).replace(
        str(previous/'libfast_perception_online.so'), str(library)).replace(
        'soname,libfast_perception_online.so', 'soname,libfast_perception_stream.so') for value in old['link_command']]
    protected = [root/'variants/unified/build/nvblox-python/nvblox_torch/cpp/libpy_nvblox.so',
                 previous/'libfast_perception_online.so', root/'env-unified.sh',
                 root/'variants/unified/src/nvblox/nvblox_torch/cpp/src/py_mapper.cu']
    before = {str(p): sha(p) for p in protected}
    record = {'source_sha256': sha(source), 'compile_command': compiler, 'link_command': linker,
              'cwd': str(build), 'torch': torch.__version__, 'cuda': torch.version.cuda,
              'scope': 'New read-only query library; original libraries and source untouched',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'protected_before': before, 'success': False}
    try:
        with (trial/'build.log').open('x') as log:
            for command in [compiler, linker]:
                log.write(shlex.join(command)+'\n'); log.flush()
                subprocess.run(command, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
        record.update(success=True, library_sha256=sha(library), library=str(library))
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(), protected_after={str(p): sha(p) for p in protected})
        (trial/'build_manifest.json').write_text(json.dumps(record, indent=2)+'\n')
        assert record['protected_after'] == before
    (directory/'build_manifest.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps({'success': record['success'], 'manifest': str(trial/'build_manifest.json'), 'library': str(library)}))
