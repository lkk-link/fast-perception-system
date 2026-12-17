"""Verify every file in the extracted directory, offline, with Python 3.11+."""
import hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
check=base/'SHA256SUMS'
seen=set()
for line in check.read_text(encoding='utf-8').splitlines():
    digest,name=line.split('  ',1)
    p=(base/name).resolve()
    if p in seen or not p.is_relative_to(base) or not p.is_file():
        raise ValueError(f'Invalid or missing member {name}')
    seen.add(p)
    with p.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
            raise ValueError(f'SHA-256 mismatch {name}')
if not seen: raise ValueError('empty manifest')
print(f'OK: {len(seen)} files match SHA-256. No benchmark was started.')
