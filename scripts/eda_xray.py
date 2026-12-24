#!/usr/bin/env python3
"""Generate EDA artifacts for X-ray manifest."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', default='data/processed/manifest_xray_unifesp_clean.csv')
    ap.add_argument('--outdir', default='outputs/eda_xray')
    args=ap.parse_args()
    out=Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(args.manifest)

    summary = {
        'rows': len(df),
        'patients': int(df['patient_id'].nunique()),
        'studies': int(df['study_id'].nunique()) if 'study_id' in df else None,
        'coarse_classes': df['label_coarse'].value_counts().to_dict(),
        'fine_classes': df['label_fine'].value_counts().to_dict(),
        'splits': {s: {'rows': int((df['split']==s).sum()), 'patients': int(df[df['split']==s]['patient_id'].nunique())} for s in ['train','val','test']},
        'multi_label_rows': int((df['label_fine_all'].fillna('').str.contains('\|')).sum()) if 'label_fine_all' in df else None,
        'photometric_interpretation': df['photometric_interpretation'].value_counts().to_dict() if 'photometric_interpretation' in df else {},
    }
    (out/'summary.json').write_text(json.dumps(summary, indent=2))

    # coarse distribution
    counts = df['label_coarse'].value_counts()
    fig,ax=plt.subplots(figsize=(9,4))
    counts.plot(kind='bar', ax=ax)
    ax.set_title('X-ray coarse class distribution (UNIFESP)'); ax.set_ylabel('Images'); ax.set_xlabel('Body part (coarse)')
    fig.tight_layout(); fig.savefig(out/'coarse_distribution.png', dpi=160); plt.close(fig)

    # fine distribution
    counts = df['label_fine'].value_counts()
    fig,ax=plt.subplots(figsize=(11,4))
    counts.plot(kind='bar', ax=ax)
    ax.set_title('X-ray fine class distribution (22 labels)'); ax.set_ylabel('Images')
    fig.tight_layout(); fig.savefig(out/'fine_distribution.png', dpi=160); plt.close(fig)

    # split by coarse
    pivot = df.pivot_table(index='label_coarse', columns='split', values='sop_instance_uid', aggfunc='count', fill_value=0)
    pivot = pivot.reindex(columns=['train','val','test'])
    fig,ax=plt.subplots(figsize=(9,4))
    pivot.plot(kind='bar', ax=ax)
    ax.set_title('X-ray split counts by coarse label (patient-level split)'); ax.set_ylabel('Images')
    fig.tight_layout(); fig.savefig(out/'split_by_coarse.png', dpi=160); plt.close(fig)

    # photometric
    if 'photometric_interpretation' in df:
        vc=df['photometric_interpretation'].fillna('UNKNOWN').value_counts()
        fig,ax=plt.subplots(figsize=(5,4))
        vc.plot(kind='bar', ax=ax)
        ax.set_title('DICOM Photometric Interpretation'); ax.set_ylabel('Images')
        fig.tight_layout(); fig.savefig(out/'photometric_interpretation.png', dpi=160); plt.close(fig)

    print(json.dumps({'outdir':str(out), **{k:v for k,v in summary.items() if k!='coarse_classes' and k!='fine_classes'}}, indent=2))

if __name__=='__main__':
    main()
