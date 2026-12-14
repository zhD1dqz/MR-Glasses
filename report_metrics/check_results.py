"""Recalculate the report's crop metrics with the Python standard library."""
from pathlib import Path
import csv
import json

HERE = Path(__file__).resolve().parent
with (HERE / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 3934 and len({r['crop_id'] for r in rows}) == 3934

# Reconstruct the image and fusion decisions from the deployed entry thresholds.
for r in rows:
    r['label'] = int(r['label'])
    r['landmarks'] = int(r['landmark_prediction'])
    r['cached'] = int(r['cached_prediction'])
    r['image'] = int(float(r['image_score']) >= 0.5686260461807251)
    r['fusion'] = int(r['image'] and float(r['student_gap']) < 0.60)


def summarize(samples, key):
    tp, fp, fn, tn = [sum(r['label'] == y and r[key] == pred for r in samples)
                      for y, pred in [(1, 1), (0, 1), (1, 0), (0, 0)]]
    print(f"{key:10} {tp:4} {fp:4} {fn:4} {tn:4}  {(tp+tn)/len(samples):7.2%} "
          f"{tp/(tp+fn):7.2%} {fp/(fp+tn):7.2%} {2*tp/(2*tp+fp+fn):7.2%}")


print("Tables III and IV")
print("Method       TP   FP   FN   TN      Acc  Recall     FPR      F1")
for method in ('landmarks', 'cached', 'image', 'fusion'):
    summarize(rows, method)
for group in sorted({r['group'] for r in rows}):
    print("Capture group", group)
    summarize([r for r in rows if r['group'] == group], 'landmarks')
for near in (True, False):
    # This diagnostic uses the cached gap. The fusion gate uses the student gap.
    neg = [r for r in rows if not r['label'] and (float(r['cached_gap']) <= 0.30) == near]
    print('Cached gap', '<= 0.30' if near else '> 0.30', 'negatives', len(neg),
          'image FP', sum(r['image'] for r in neg), 'fusion FP', sum(r['fusion'] for r in neg))

video = json.loads((HERE / 'video.json').read_text(encoding='utf-8'))
print("Table V from saved replay statistics, frames", video['frames'],
      "differing outputs", video['differing_output_frames'])
for name, key in [('Always on', '每帧融合'), ('Adaptive', '自适应融合')]:
    v = video['modes'][key]
    print(name, v['calls'], 'calls, mean / P50 / P95 (ms)',
          *(f'{v[field]:.2f}' for field in ('mean_ms', 'p50_ms', 'p95_ms')))

