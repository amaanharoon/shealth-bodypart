#!/usr/bin/env python3
"""Prepare GRAZPEDWRI-DX (wrist X-rays) manifest with patient-level split.
Filename pattern: {patient}_{study}_{num}_WRI-{side}{view}_{sex}{age}.png
All images are wrist X-rays -> coarse Hand, fine Wrist.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
from collections import Counter

def split_for_patient(pid: str, train=0.7, val=0.15, seed=42):
    # stable hash by patient id
    h=int(hashlib.md5((seed+':'+pid).encode()).hexdigest(),16)%10000/10000.0
    if h < train: return 'train'
    if h < train+val: return 'val'
    return 'test'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root', default='data/raw/grazpedwri_dx')
    ap.add_argument('--out', default='data/processed/manifest_grazpedwri.csv')
    ap.add_argument('--combined-out', default='data/processed/manifest_unifesp_ext_graz.csv')
    ap.add_argument('--base', default='data/processed/manifest_unifesp_plus_external.csv')
    ap.add_argument('--seed', type=int, default=42)
    args=ap.parse_args()
    root=Path(args.root)
    files=sorted([p for p in root.rglob('*.png')])
    rows=[]
    for p in files:
        name=p.name
        parts=name.split('_')
        patient=parts[0] if parts else name
        rows.append({
            'path': str(p.resolve()),
            'png_path': str(p.resolve()),
            'label_fine': 'Wrist',
            'label_coarse': 'Hand',
            'split': split_for_patient(patient, seed=str(args.seed)),
            'source': 'grazpedwri_dx',
            'source_label': 'Wrist',
            'patient_id': patient,
            'modality': 'XR',
        })
    # write
    cols=['path','png_path','label_fine','label_coarse','split','source','source_label','patient_id','modality']
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out,'w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    # combine
    import pandas as pd
    base=pd.read_csv(args.base)
    base['source']=base.get('source','unifesp')
    ext=pd.DataFrame(rows)
    for c in base.columns:
        if c not in ext.columns: ext[c]=''
    for c in ext.columns:
        if c not in base.columns: base[c]=''
    comb=pd.concat([base[ext.columns], ext], ignore_index=True)
    comb.to_csv(args.combined_out, index=False)
    report={
        'graz_n': len(rows),
        'graz_patients': len(set(r['patient_id'] for r in rows)),
        'graz_by_split': dict(Counter(r['split'] for r in rows)),
        'graz_by_patient_split': dict(Counter([split_for_patient(pid, seed=str(args.seed)) for pid in set(r['patient_id'] for r in rows)])),
        'combined_n': len(comb),
        'combined_by_source': comb['source'].fillna('unknown').value_counts().to_dict(),
        'combined_by_split': comb['split'].value_counts().to_dict(),
        'combined_by_coarse': comb['label_coarse'].value_counts().to_dict(),
    }
    Path(args.out).with_suffix('.report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__=='__main__':
    main()
