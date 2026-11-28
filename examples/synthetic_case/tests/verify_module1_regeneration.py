#!/usr/bin/env python3
"""Read-only hash check of canonical Module 1 regeneration vs frozen reference."""
from pathlib import Path
import argparse,hashlib,sys
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('fresh',type=Path,help='Freshly generated module_1_generated_data directory')
p.add_argument('--baseline',type=Path,required=True,help='Reference module_1_generated_data directory')
a=p.parse_args()
rel=[]
for folder in ('area_per_reuse','population_per_town','reuse_network_length','subcatchments'):
    rel += [q.relative_to(a.baseline) for q in sorted((a.baseline/folder).glob('*.csv'))]
if not rel:
    raise SystemExit('No reference CSV data found')
counts={'matched':0,'missing':0,'different':0}
for r in rel:
    before=a.baseline/r; after=a.fresh/r
    if not after.is_file():status='missing'
    elif hashlib.sha256(after.read_bytes()).digest()==hashlib.sha256(before.read_bytes()).digest():status='matched'
    else:status='different'
    counts[status]+=1
    if status!='matched':print(status, r.as_posix())
print('VERIFICATION SUMMARY',counts, 'CSV files compared',len(rel))
if counts['missing'] or counts['different']:
    print('Mismatches require manual comparison; do not overwrite the validated baseline.')
    sys.exit(1)
print('PASS: all generated CSV bytes match baseline')
