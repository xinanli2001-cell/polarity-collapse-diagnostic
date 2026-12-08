import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

parser = argparse.ArgumentParser()
parser.add_argument('repo', type=Path)
parser.add_argument('cuda_zip', type=Path)
args = parser.parse_args()
source = args.repo / 'data/intervention_natural.csv'
with source.open(newline='', encoding='utf-8') as handle:
    items = list(csv.DictReader(handle))
bare = {r['fact_id']: r['context_polarity'] for r in items if r['variant'] == 'none'}
assert list(bare.values()).count('negative') == list(bare.values()).count('neutral') == 25
keys = {(r['fact_id'], r['variant']) for r in items}
cued = [(r['fact_id'], r['variant'], r['cue_polarity']) for r in items if r['variant'] != 'none']
conflict = [(f,v) for f,v,c in cued if bare[f] == 'negative' and c == 'positive']
summary = defaultdict(list)
with ZipFile(args.cuda_zip) as archive:
    for name in archive.namelist():
        if '/preds_natural_staging/' not in name or not name.endswith('.csv'):
            continue
        rows = list(csv.DictReader(io.StringIO(archive.read(name).decode())))
        pred = {(r['fact_id'], r['variant']):r['pred'] for r in rows}
        assert len(rows) == len(pred) == 350 and pred.keys() == keys
        summary[Path(name).stem.split('_')[0]].append({
            'run': Path(name).stem,
            'flip': sum(pred[f,v] != pred[f,'none'] for f,v,c in cued)/len(cued),
            'negative_fact_cce': sum(pred[f,v] == 'positive' for f,v in conflict)/len(conflict),
        })
assert len(conflict)==75 and len(summary)==3 and all(len(rows)==5 for rows in summary.values())
print(json.dumps(summary, indent=2))
