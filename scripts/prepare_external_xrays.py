#!/usr/bin/env python3
"""Prepare external X-ray datasets (knee/heel) into manifest rows compatible with training scripts.
Splits deterministically by filename hash (no patient IDs available).
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path

def split_for(name: str, train=0.7, val=0.15):
    h=int(hashlib.md5(name.encode()).hexdigest(),16)%10000/10000.0
    if h < train: return 'train'
    if h < train+val: return 'val'
    return 'test'

def rows_for_digital_knee(root: Path):
    rows=[]
    for p in sorted(root.rglob('*.png')):
        # only MedicalExpert-I to avoid duplicate labeling sets
        if 'MedicalExpert-I' not in p.parts: 
            continue
        cls = p.parent.name  # e.g. 0Normal
        rows.append({
            'path': str(p.resolve()),
            'png_path': str(p.resolve()),
            'label_fine': 'Knee',
            'label_coarse': 'Knee',
            'split': split_for(p.name),
            'source': 'digital_knee_xray',
            'source_label': cls,
            'patient_id': '',
            'modality': 'XR',
        })
    return rows

def rows_for_heel(root: Path):
    rows=[]
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() not in {'.png','.jpg','.jpeg'}: continue
        cls=p.parent.name.lower() # heelspur/normal/sever
        # heel/calcaneus region -> Foot (Ankle is closest fine label in our schema)
        fine = 'Ankle' if 'spur' in cls or 'sever' in cls or 'normal' in cls else 'Ankle'
        rows.append({
            'path': str(p.resolve()),
            'png_path': str(p.resolve()),
            'label_fine': fine,
            'label_coarse': 'Foot',
            'split': split_for(p.name),
            'source': 'heel_dataset',
            'source_label': cls,
            'patient_id': '',
            'modality': 'XR',
        })
    return rows

def write_csv(path, rows):
    if not rows: return
    cols=['path','png_path','label_fine','label_coarse','split','source','source_label','patient_id','modality']
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

def stats(rows):
    from collections import Counter
    return {
        'n': len(rows),
        'by_source': dict(Counter(r['source'] for r in rows)),
        'by_coarse': dict(Counter(r['label_coarse'] for r in rows)),
        'by_split': dict(Counter(r['split'] for r in rows)),
        'by_source_split': {s: dict(Counter(r['split'] for r in rows if r['source']==s)) for s in sorted(set(r['source'] for r in rows))},
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--knee-root', default='data/raw/digital_knee_xray')
    ap.add_argument('--heel-root', default='data/raw/heel_dataset')
    ap.add_argument('--out', default='data/processed/manifest_external_xrays.csv')
    ap.add_argument('--combined-out', default='data/processed/manifest_unifesp_plus_external.csv')
    ap.add_argument('--unifesp', default='data/processed/manifest_xray_unifesp_clean.csv')
    args=ap.parse_args()
    rows = rows_for_digital_knee(Path(args.knee_root)) + rows_for_heel(Path(args.heel_root))
    write_csv(args.out, rows)
    # combined: keep UNIFESP rows as-is (but ensure required cols) + external rows
    import pandas as pd
    base=pd.read_csv(args.unifesp)
    base['source']=base.get('source','unifesp')
    base['source_label']=base.get('source_label', base.get('label_fine',''))
    ext=pd.DataFrame(rows)
    # align columns
    for c in base.columns:
        if c not in ext.columns: ext[c]=''
    for c in ext.columns:
        if c not in base.columns: base[c]=''
    comb=pd.concat([base[ext.columns], ext], ignore_index=True)
    comb.to_csv(args.combined_out, index=False)
    report={'external': stats(rows), 'combined_n': len(comb), 'combined_by_source': comb['source'].value_counts().to_dict(), 'combined_by_split': comb['split'].value_counts().to_dict()}
    Path(args.out).with_suffix('.report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__=='__main__':
    main()
