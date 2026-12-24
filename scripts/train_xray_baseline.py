#!/usr/bin/env python3
"""Train/evaluate X-ray baseline on UNIFESP manifest.

- Uses label_coarse for training.
- Reports Macro-F1, per-class report, confusion matrix.
- Saves predictions for failure analysis + calibration plot data.
"""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models

from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    from shealth_bodypart.dicom_utils import load_image
except Exception:
    load_image = None


class XrayDataset(Dataset):
    def __init__(self, df, label_to_idx, image_size=224, train=False, use_dicom=False):
        self.df=df.reset_index(drop=True)
        self.label_to_idx=label_to_idx
        self.train=train
        self.use_dicom=use_dicom
        norm = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        if train:
            self.tf = transforms.Compose([
                transforms.Resize((image_size,image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                norm,
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((image_size,image_size)),
                transforms.ToTensor(),
                norm,
            ])
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row=self.df.iloc[idx]
        if self.use_dicom:
            p = row.get('path') or row.get('png_path')
            if load_image is None:
                raise RuntimeError('DICOM loader unavailable; install pydicom or use PNG mode')
            img = load_image(p, use_voi_lut=True, window=None)
        else:
            p=row['png_path'] if isinstance(row.get('png_path',''), str) and row.get('png_path','') else row['path']
            img=Image.open(p).convert('RGB')
        x=self.tf(img)
        y=self.label_to_idx[row['label_coarse']]
        return x,y,idx


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', default='data/processed/manifest_xray_unifesp_clean.csv')
    ap.add_argument('--outdir', default='outputs/xray_baseline')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--image-size', type=int, default=224)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--max-train', type=int, default=0, help='debug: limit train rows (0=all)')
    ap.add_argument('--max-eval', type=int, default=0, help='debug: limit val/test rows (0=all)')
    ap.add_argument('--use-dicom', action='store_true', help='Load DICOMs via src loader (slower) instead of PNGs. Recommended for DICOM inference alignment.')
    args=ap.parse_args()

    set_seed(args.seed)
    out=Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(args.manifest)
    # ensure png path exists; fallback to dicom path? use png for baseline speed
    df['png_path']=df['png_path'].fillna('')
    if args.use_dicom:
        df=df[df['path'].fillna('')!=''].copy()
    else:
        df=df[df['png_path']!=''].copy()
    if 'split' not in df.columns:
        raise SystemExit('manifest missing split column')

    train_df=df[df['split']=='train'].copy()
    val_df=df[df['split']=='val'].copy()
    test_df=df[df['split']=='test'].copy()
    if args.max_train>0: train_df=train_df.sample(min(args.max_train,len(train_df)), random_state=args.seed)
    if args.max_eval>0:
        val_df=val_df.sample(min(args.max_eval,len(val_df)), random_state=args.seed)
        test_df=test_df.sample(min(args.max_eval,len(test_df)), random_state=args.seed)

    labels=sorted(df['label_coarse'].unique())
    label_to_idx={l:i for i,l in enumerate(labels)}
    idx_to_label={i:l for l,i in label_to_idx.items()}
    (out/'labels.json').write_text(json.dumps({'labels':labels,'label_to_idx':label_to_idx}, indent=2))

    train_ds=XrayDataset(train_df,label_to_idx,args.image_size,train=True,use_dicom=args.use_dicom)
    val_ds=XrayDataset(val_df,label_to_idx,args.image_size,train=False,use_dicom=args.use_dicom)
    test_ds=XrayDataset(test_df,label_to_idx,args.image_size,train=False,use_dicom=args.use_dicom)

    # class weights / sampler
    class_counts=train_df['label_coarse'].value_counts().reindex(labels).fillna(1).values.astype(float)
    class_weights=1.0/np.sqrt(class_counts)
    class_weights=class_weights / class_weights.mean()
    sample_weights=[class_weights[label_to_idx[l]] for l in train_df['label_coarse']]
    sampler=WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device',device)
    print('train/val/test', len(train_ds), len(val_ds), len(test_ds))

    train_loader=DataLoader(train_ds,batch_size=args.batch_size,sampler=sampler,num_workers=args.num_workers)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers)
    test_loader=DataLoader(test_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers)

    model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc=nn.Linear(model.fc.in_features, len(labels))
    model=model.to(device)

    criterion=nn.CrossEntropyLoss(weight=torch.tensor(class_weights,dtype=torch.float32,device=device))
    optim=torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val=-1
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        total=0; loss_sum=0.0
        for x,y,_ in train_loader:
            x=x.to(device); y=y.to(device)
            optim.zero_grad()
            logits=model(x)
            loss=criterion(logits,y)
            loss.backward(); optim.step()
            loss_sum += float(loss.item())*len(y); total+=len(y)
        train_loss=loss_sum/max(total,1)

        # val
        model.eval()
        ys=[]; ps=[]
        with torch.no_grad():
            for x,y,_ in val_loader:
                x=x.to(device)
                logits=model(x)
                pred=logits.argmax(1).cpu().numpy().tolist()
                ps.extend(pred); ys.extend(y.numpy().tolist())
        val_f1=f1_score(ys,ps,average='macro',zero_division=0)
        history.append({'epoch':epoch,'train_loss':train_loss,'val_macro_f1':val_f1})
        print(f'epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} val_macro_f1={val_f1:.4f}')
        if val_f1>=best_val:
            best_val=val_f1
            torch.save({'model_state':model.state_dict(),'labels':labels,'args':vars(args)}, out/'model_best.pt')

    (out/'history.json').write_text(json.dumps(history, indent=2))

    # evaluate
    ckpt=torch.load(out/'model_best.pt', map_location=device)
    model.load_state_dict(ckpt['model_state']); model.eval()

    def run_eval(loader, split_name):
        ys=[]; ps=[]; confs=[]; idxs=[]; top2=[]
        with torch.no_grad():
            for x,y,idx in loader:
                x=x.to(device)
                logits=model(x)
                prob=torch.softmax(logits,dim=1)
                c,pred=prob.max(1)
                # top2 margin
                sortedp,_=prob.sort(dim=1, descending=True)
                margin=(sortedp[:,0]-sortedp[:,1]).cpu().numpy().tolist() if prob.shape[1]>1 else [1.0]*len(y)
                ys.extend(y.numpy().tolist()); ps.extend(pred.cpu().numpy().tolist());
                confs.extend(c.cpu().numpy().tolist()); idxs.extend(idx.numpy().tolist()); top2.extend(margin)
        macro=f1_score(ys,ps,average='macro',zero_division=0)
        report=classification_report(ys,ps,target_names=labels,output_dict=True,zero_division=0)
        cm=confusion_matrix(ys,ps,labels=list(range(len(labels))))
        # save artifacts
        (out/f'metrics_{split_name}.json').write_text(json.dumps({'macro_f1':macro,'report':report}, indent=2))
        # confusion matrix plot
        fig,ax=plt.subplots(figsize=(10,8))
        im=ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(f'Confusion Matrix ({split_name}) macro_f1={macro:.3f}')
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j,i,cm[i,j],ha='center',va='center',fontsize=7)
        fig.tight_layout(); fig.savefig(out/f'confusion_matrix_{split_name}.png', dpi=160); plt.close(fig)

        # predictions / failures
        pred_df = (test_df if split_name=='test' else val_df).iloc[idxs].copy() if False else None
        # build from original split df using idxs into dataset
        src = test_df if split_name=='test' else (val_df if split_name=='val' else train_df)
        src = src.reset_index(drop=True).iloc[idxs].copy()
        src['true_label']= [idx_to_label[i] for i in ys]
        src['pred_label']= [idx_to_label[i] for i in ps]
        src['confidence']=confs
        src['top2_margin']=top2
        src['correct']=src['true_label']==src['pred_label']
        src.to_csv(out/f'predictions_{split_name}.csv', index=False)
        src[~src['correct']].to_csv(out/f'failures_{split_name}.csv', index=False)

        # calibration (simple reliability bins)
        bins=np.linspace(0,1,11)
        bin_ids=np.digitize(np.array(confs), bins)-1
        calib=[]
        for b in range(len(bins)-1):
            mask=bin_ids==b
            if mask.sum()==0: continue
            acc=np.array((np.array(ys)==np.array(ps)))[mask].mean()
            conf=np.array(confs)[mask].mean()
            calib.append({'bin':f'{bins[b]:.1f}-{bins[b+1]:.1f}','count':int(mask.sum()),'accuracy':float(acc),'confidence':float(conf)})
        (out/f'calibration_{split_name}.json').write_text(json.dumps(calib, indent=2))
        # plot
        if calib:
            fig,ax=plt.subplots(figsize=(5,5))
            ax.plot([0,1],[0,1],'--', color='gray')
            ax.plot([c['confidence'] for c in calib],[c['accuracy'] for c in calib], marker='o')
            ax.set_xlabel('Confidence'); ax.set_ylabel('Accuracy'); ax.set_title(f'Calibration ({split_name})')
            fig.tight_layout(); fig.savefig(out/f'calibration_{split_name}.png', dpi=160); plt.close(fig)
        return macro

    val_macro=run_eval(val_loader,'val')
    test_macro=run_eval(test_loader,'test')
    summary={'val_macro_f1':val_macro,'test_macro_f1':test_macro,'labels':labels,'n_train':len(train_df),'n_val':len(val_df),'n_test':len(test_df)}
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__=='__main__':
    main()
