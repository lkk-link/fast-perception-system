"""Build an offline, self-contained comparison page. Uses measured data only."""
from collections import defaultdict
from statistics import fmean
from analyze import ROOT, SUPPLEMENT, samples, read
import json


def trace(folder):
    points = samples(folder)
    by_second = defaultdict(list)
    for t, vin, compute, soc in points:
        by_second[(t-points[0][0])//1_000_000_000].append((vin,compute,soc))
    return [[s, *(round(fmean(c),4) for c in zip(*items)), len(items)]
            for s,items in sorted(by_second.items())]


def build(data, source, out):
    obj = dict(data)
    obj['traces'] = {k:trace(source/k) for k,r in obj['supplemental_81ms'].items() if r['status']=='OK'}
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',',':')).replace('<','\\u003c')
    page = (ROOT/'report.html.in').read_text(encoding='utf-8')
    out.write_text(page.replace('__EMBEDDED__', raw),encoding='utf-8')


if __name__=='__main__':
    build(read(ROOT/'power_audit.json'), ROOT/'adjusted_81ms'/SUPPLEMENT, ROOT/'index.html')
