"""Verify without extracting raw frames or executing mapping. Python 3.11+."""
from pathlib import Path
import hashlib, json, tarfile, os, sys
os.chdir(Path(__file__).resolve().parent)

def require(ok,name):
    if not ok: raise ValueError(name)
def sha(stream):
    return hashlib.file_digest(stream,'sha256').hexdigest()
def digest(path):
    with path.open('rb') as f: return sha(f)
def read_sums(path,check=True):
    root=path.parent.resolve()
    pairs={}
    for line in path.read_text(encoding='utf-8').splitlines():
        h,k=line.split('  ',1)
        require(k not in pairs and (root/k).resolve().is_relative_to(root),k)
        if check: require(h==digest(root/k),k)
        pairs[k]=h
    return pairs
def verify_archive(path,checks):
    n=len(checks)
    with tarfile.open(path,'r|gz') as t:
        for member in t:
            if member.isdir(): continue
            require(member.isfile() and member.name in checks,member.name)
            require(sha(t.extractfile(member))==checks.pop(member.name),member.name)
    require(not checks,str(list(checks)[:2]))
    return n
if '--raw' in sys.argv:
    report={'robot_file_count':len(read_sums(Path('transfer.sha256')))}
    arc=Path('raw/raw_field01.tar.gz')
    report['raw_sha256']=read_sums(Path(str(arc)+'.sha256'))[arc.name]
    raw_list=arc.with_name('raw_field01.sha256')
    checks=read_sums(raw_list,False)
    require(len(checks)==2660,'Raw count')
    checks[raw_list.name]=digest(raw_list)
    report['raw_frames']=verify_archive(arc,checks)-1
    report['success']=True
    print(report)
    Path('pc_live_check.json').write_text(json.dumps(report,indent=2)+'\n')
else:
    result=json.loads(Path('pc_live_check.json').read_bytes())
    result['checked_files']=len(read_sums(Path('transfer.sha256')))
    result['benchmark']=[]
    for p in sorted(Path('results').glob('*.tar.gz')):
        nm=p.name.removesuffix('.tar.gz')
        sums=p.parent/nm/'SHA256SUMS'
        keys=read_sums(sums)
        keys[sums.name]=digest(sums)
        h=read_sums(Path(str(p)+'.sha256'))[p.name]
        total=verify_archive(p,{nm+'/'+k:v for k,v in keys.items()})
        result['benchmark'].append(dict(stamp=nm,sha256=h,members=total))
    require(len(result['benchmark'])>=2,'Missing benchmark archive')
    result['visuals']={p.name:digest(p) for p in sorted(Path('visuals').iterdir()) if p.is_file()}
    print(result['benchmark'])
    Path('pc_verification.json').write_text(json.dumps(result,indent=2)+'\n')
