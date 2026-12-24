#!/usr/bin/env python3
"""Sample N test images per external dataset and run predictor."""
from __future__ import annotations
import argparse, json, random, subprocess, sys
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', default='data/processed/manifest_unifesp_plus_external.csv')
    ap.add_argument('--sources', nargs='+', default=['digital_knee_xray','heel_dataset'])
    ap.add_argument('--split', default='test')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--coarse-model', default='outputs/xray_coarse_combined/model_best.pt')
    ap.add_argument('--coarse-labels', default='outputs/xray_coarse_combined/labels.json')
    ap.add_argument('--fine-model', default='outputs/xray_fine_dicom/model_best.pt')
    ap.add_argument('--fine-labels', default='outputs/xray_fine_dicom/labels.json')
    args=ap.parse_args()
    df=pd.read_csv(args.manifest)
    rng=random.Random(args.seed)
    rows=[]
    for src in args.sources:
        sub=df[(df['source']==src) & (df['split']==args.split)].copy()
        if len(sub)==0:
            sub=df[df['source']==src].copy()
        sample=sub.sample(min(args.n,len(sub)), random_state=args.seed) if len(sub)>args.n else sub
        for _,r in sample.iterrows():
            img=r['png_path'] if isinstance(r.get('png_path',''),str) and r.get('png_path','') else r['path']
            cmd=[sys.executable,'scripts/predict_xray.py','--image',img,'--coarse-model',args.coarse_model,'--coarse-labels',args.coarse_labels,'--fine-model',args.fine_model,'--fine-labels',args.fine_labels]
            p=subprocess.run(cmd,capture_output=True,text=True)
            rec={'source':src,'expected_coarse':r.get('label_coarse'),'expected_fine':r.get('label_fine'),'image':img}
            if p.returncode!=0:
                rec['error']=(p.stderr or p.stdout)[-300:]; rows.append(rec); continue
            j=json.loads(p.stdout)
            rec.update({'pred':j.get('predicted_display'),'pred_coarse':j.get('predicted_coarse_label'),'conf':j.get('confidence'),'needs_review':j.get('needs_review'),'decision_source':j.get('decision_source'),'raw':(j.get('raw_coarse_prediction'),j.get('raw_fine_prediction'))})
            rec['coarse_correct']= (rec['pred_coarse']==rec['expected_coarse'])
            rows.append(rec)
    out={'n':len(rows),'correct':sum(1 for r in rows if r.get('coarse_correct')),'by_source':{}}
    for src in args.sources:
        rs=[r for r in rows if r['source']==src]
        out['by_source'][src]={'n':len(rs),'correct':sum(1 for r in rs if r.get('coarse_correct'))}
    print(json.dumps(out, indent=2))
    print('---')
    for r in rows:
        print(f"[{r['source']}] ok={r.get('coarse_correct')} exp={r.get('expected_coarse')} pred={r.get('pred')} conf={r.get('conf')} review={r.get('needs_review')} src={r.get('decision_source')} img={Path(r['image']).name}")

if __name__=='__main__':
    main()
