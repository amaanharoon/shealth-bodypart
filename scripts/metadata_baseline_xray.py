#!/usr/bin/env python3
"""Stage 3: compare DICOM metadata features vs image model.

Metadata baseline uses simple tabular features from train_df.csv.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', default='data/processed/manifest_xray_unifesp_clean.csv')
    ap.add_argument('--metadata-csv', default='data/raw/unifesp-png/train_df.csv')
    ap.add_argument('--outdir', default='outputs/metadata_baseline_xray')
    args=ap.parse_args()
    out=Path(args.outdir); out.mkdir(parents=True, exist_ok=True)

    m=pd.read_csv(args.manifest)
    meta=pd.read_csv(args.metadata_csv)
    meta['sop']=meta['SOPInstanceUID']
    df=m.merge(meta, left_on='sop_instance_uid', right_on='sop', how='left')

    target='label_coarse'
    # Feature sets
    cat_cols=[c for c in ['PhotometricInterpretation','Modality','RescaleType','PatientSex'] if c in df.columns]
    num_cols=[c for c in ['Rows','Columns','BitsStored','PixelSpacing','PixelSpacing1','WindowCenter','WindowWidth','img_min','img_max','img_mean','img_std'] if c in df.columns]
    # Coerce numeric
    for c in num_cols:
        df[c]=pd.to_numeric(df[c], errors='coerce')

    X_train=df[df['split']=='train'][cat_cols+num_cols]
    y_train=df[df['split']=='train'][target]
    X_test=df[df['split']=='test'][cat_cols+num_cols]
    y_test=df[df['split']=='test'][target]

    pre=ColumnTransformer([
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('oh', OneHotEncoder(handle_unknown='ignore'))]), cat_cols),
        ('num', Pipeline([('imp', SimpleImputer(strategy='median'))]), num_cols),
    ])
    clf=Pipeline([('pre', pre), ('lr', LogisticRegression(max_iter=1000, class_weight='balanced'))])
    clf.fit(X_train,y_train)
    pred=clf.predict(X_test)
    macro=f1_score(y_test,pred,average='macro',zero_division=0)
    report=classification_report(y_test,pred,output_dict=True,zero_division=0)

    summary={
        'model':'LogisticRegression(metadata-only)',
        'target':target,
        'features':{'categorical':cat_cols,'numeric':num_cols},
        'n_train':int(len(X_train)),'n_test':int(len(X_test)),
        'test_macro_f1':float(macro),
        'notes':[
            'This baseline uses only DICOM/metadata-like tabular fields (no image pixels).',
            'Compare against image model Macro-F1 to show image content is needed/reliable.',
            'BodyPartExamined/Manufacturer were empty in this dataset export, limiting metadata signal.'
        ],
        'report':report,
    }
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='report'}, indent=2))

if __name__=='__main__':
    main()
