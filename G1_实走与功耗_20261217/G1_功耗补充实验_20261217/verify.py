"""Verify a G1 supplemental transfer and all three experiment archives. Python 3.11+."""
import hashlib, json, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STANDARD = '20261217T042157_891993Z'
PREFLIGHT = '20261217T043734_271207Z'
SUPPLEMENT = '20261217T043752_427645Z'


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def listed(path):
    root = path.resolve().parent
    records = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        value, name = line.split('  ', 1)
        file = root/name
        require(name not in records and file.resolve().is_relative_to(root), name)
        require(digest(file) == value, file)
        records[name] = value
    require(records, path)
    return records


def experiment(root):
    file = root.with_name(root.name+'.tar.gz')
    sha256 = listed(file.with_name(file.name+'.sha256'))[file.name]
    checks = listed(root/'SHA256SUMS')
    checks['SHA256SUMS'] = digest(root/'SHA256SUMS')
    expected = {root.name+'/'+k: v for k, v in checks.items()}
    with tarfile.open(file, 'r|gz') as tar:
        for member in tar:
            require(member.isfile() and member.name in expected, member.name)
            with tar.extractfile(member) as f:
                require(hashlib.file_digest(f,'sha256').hexdigest() == expected.pop(member.name), member.name)
    require(not expected, expected)
    suite = json.loads((root/'suite.json').read_bytes())
    return dict(name=root.name,sha256=sha256,verified_files=len(checks)-1,
                archive_members=len(checks),suite_passed=suite['passed'])


def main():
    data = listed(ROOT/'transfer.sha256')
    field = ROOT.parent/'G1_实走交付_20261217'/'runs'/'field01'/'input_received'
    field_count = 0
    if field.is_dir():
        for line in (ROOT/'logs'/'field01.sha256').read_text(encoding='utf-8').splitlines():
            value, filename = line.split('  ', 1)
            require(Path(filename).name == filename and digest(field/filename) == value, filename)
            field_count += 1
        require(field_count == 194, 'field01 NPZ count')
    items = [experiment(ROOT/'standard_100ms'/STANDARD)]
    items.extend(experiment(ROOT/'adjusted_81ms'/name) for name in (PREFLIGHT, SUPPLEMENT))
    checks = (ROOT/'logs'/'onboard-check.txt').read_text(encoding='utf-8').splitlines()
    expected = sum(i['archive_members'] for i in items[1:])
    require(len(checks) == expected and all(row.endswith(': OK') for row in checks), 'onboard checks')
    result = dict(transfer_files=len(data),onboard_checks=expected,experiments=items,
                  matched_original_npz=field_count,
                  integrity_verified=True)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
