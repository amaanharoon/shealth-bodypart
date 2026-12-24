#!/usr/bin/env python3
"""Evaluate predictor on local DICOM samples (downloads/manual)."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--glob', action='append', default=[])
    ap.add_argument('--coarse-model', default='outputs/xray_coarse_dicom/model_best.pt')
    ap.add_argument('--coarse-labels', default='outputs/xray_coarse_dicom/labels.json')
    ap.add_argument('--fine-model', default='outputs/xray_fine_dicom/model_best.pt')
    ap.add_argument('--fine-labels', default='outputs/xray_fine_dicom/labels.json')
    args=ap.parse_args()
    paths=[]
    for g in (args.glob or ['data/raw/external_dicom/**/*.dcm','data/raw/tcia_covid_dx/**/*.dcm','/Users/amaan/Downloads/*.dcm']):
        paths.extend([p for p in Path().glob(g)] if not g.startswith('/') else list(Path('/').glob(g.lstrip('/'))))
    # de-dup
    seen=set(); uniq=[]
    for p in paths:
        s=str(p.resolve())
        if s in seen or not p.is_file(): continue
        # skip obvious non-image dicoms
        name=p.name.lower()
        if name.startswith('sr-') or name.startswith('pdf-'): continue
        seen.add(s); uniq.append(p)
    rows=[]
    for p in sorted(uniq):
        cmd=[sys.executable,'scripts/predict_xray.py','--image',str(p),'--coarse-model',args.coarse_model,'--coarse-labels',args.coarse_labels,'--fine-model',args.fine_model,'--fine-labels',args.fine_labels]
        r=subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode!=0:
            rows.append({'image':str(p),'error':(r.stderr or r.stdout)[-400:]})
            continue
        try:
            j=json.loads(r.stdout)
        except Exception:
            rows.append({'image':str(p),'error':r.stdout[-400:]})
            continue
        rows.append({'image':str(p),'pred':j.get('predicted_display'),'conf':j.get('confidence'),'needs_review':j.get('needs_review'),'source':j.get('decision_source'),'raw':(j.get('raw_coarse_prediction'),j.get('raw_fine_prediction')),'meta':j.get('metadata_coarse_guess'),'reasons':j.get('review_reasons')})
    print(json.dumps(rows, indent=2))

if __name__=='__main__':
    main()
