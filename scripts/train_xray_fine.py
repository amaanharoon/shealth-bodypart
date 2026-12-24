#!/usr/bin/env python3
"""Train/evaluate X-ray fine-label (22-class) baseline on UNIFESP manifest."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch, torch.nn as nn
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

FINE_TO_COARSE = {
    "Chest":"Chest","CervicalSpine":"Spine","ThoracicSpine":"Spine","LumbarSpine":"Spine",
    "Skull":"Skull","Sinus":"Skull","Pelvis":"Pelvis","Hip":"Pelvis","Shoulder":"Shoulder","Clavicles":"Shoulder",
    "Hand":"Hand","Finger":"Hand","Wrist":"Hand","Forearm":"Hand","Elbow":"Hand","Knee":"Knee",
    "Feet":"Foot","Ankle":"Foot","LowerLeg":"Foot","Abdomen":"Other","Thigh":"Other","Others":"Other"
}

class DS(Dataset):
    def __init__(self, df, label_to_idx, image_size=224, train=False, use_dicom=False):
        self.df=df.reset_index(drop=True); self.label_to_idx=label_to_idx; self.use_dicom=use_dicom
        norm=transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        if train:
            self.tf=transforms.Compose([transforms.Resize((image_size,image_size)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(10),transforms.ColorJitter(brightness=0.15,contrast=0.15),transforms.ToTensor(),norm])
        else:
            self.tf=transforms.Compose([transforms.Resize((image_size,image_size)),transforms.ToTensor(),norm])
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row=self.df.iloc[idx]
        if self.use_dicom:
            p=row.get('path') or row.get('png_path')
            if load_image is None: raise RuntimeError('DICOM loader unavailable')
            img=load_image(p, use_voi_lut=True, window=None)
        else:
            p=row['png_path'] if isinstance(row.get('png_path',''),str) and row.get('png_path','') else row['path']
            img=Image.open(p).convert('RGB')
        return self.tf(img), self.label_to_idx[row['label_fine']], idx

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', default='data/processed/manifest_xray_unifesp_clean.csv')
    ap.add_argument('--outdir', default='outputs/xray_fine')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--image-size', type=int, default=224)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--use-dicom', action='store_true', help='Load DICOMs via src loader instead of PNGs.')
    args=ap.parse_args()
    set_seed(args.seed)
    out=Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(args.manifest)
    df['png_path']=df['png_path'].fillna('')
    if args.use_dicom:
        df=df[df['path'].fillna('')!=''].copy()
    else:
        df=df[df['png_path']!=''].copy()
    labels=sorted(df['label_fine'].unique())
    label_to_idx={l:i for i,l in enumerate(labels)}
    idx_to_label={i:l for l,i in label_to_idx.items()}
    train_df=df[df['split']=='train'].copy()
    val_df=df[df['split']=='val'].copy()
    test_df=df[df['split']=='test'].copy()
    # ensure val/test only contain labels seen? keep all but report will handle zeros
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device',device,'labels',len(labels))

    counts=train_df['label_fine'].value_counts().reindex(labels).fillna(1).values.astype(float)
    class_weights=1.0/np.sqrt(counts); class_weights=class_weights/class_weights.mean()
    sample_weights=[class_weights[label_to_idx[l]] for l in train_df['label_fine']]
    sampler=WeightedRandomSampler(sample_weights,num_samples=len(sample_weights),replacement=True)

    train_loader=DataLoader(DS(train_df,label_to_idx,args.image_size,True,use_dicom=args.use_dicom),batch_size=args.batch_size,sampler=sampler)
    val_loader=DataLoader(DS(val_df,label_to_idx,args.image_size,False,use_dicom=args.use_dicom),batch_size=args.batch_size,shuffle=False)
    test_loader=DataLoader(DS(test_df,label_to_idx,args.image_size,False,use_dicom=args.use_dicom),batch_size=args.batch_size,shuffle=False)

    model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc=nn.Linear(model.fc.in_features,len(labels))
    model=model.to(device)
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(class_weights,dtype=torch.float32,device=device))
    optim=torch.optim.AdamW(model.parameters(),lr=args.lr)
    best=-1
    for epoch in range(1,args.epochs+1):
        model.train(); tot=0; loss_sum=0.0
        for x,y,_ in train_loader:
            x=x.to(device); y=y.to(device)
            optim.zero_grad(); logits=model(x); loss=criterion(logits,y); loss.backward(); optim.step()
            loss_sum+=float(loss.item())*len(y); tot+=len(y)
        model.eval(); ys=[]; ps=[]
        with torch.no_grad():
            for x,y,_ in val_loader:
                pred=model(x.to(device)).argmax(1).cpu().numpy().tolist(); ps+=pred; ys+=y.numpy().tolist()
        f1=f1_score(ys,ps,average='macro',zero_division=0)
        print(f'epoch {epoch}/{args.epochs} loss={loss_sum/max(tot,1):.4f} val_macro_f1={f1:.4f}')
        if f1>=best:
            best=f1; torch.save({'model_state':model.state_dict(),'labels':labels,'label_to_idx':label_to_idx,'fine_to_coarse':FINE_TO_COARSE,'args':vars(args)}, out/'model_best.pt')

    ckpt=torch.load(out/'model_best.pt',map_location=device)
    model.load_state_dict(ckpt['model_state']); model.eval()
    for split_name, loader, split_df in [('val',val_loader,val_df),('test',test_loader,test_df)]:
        ys=[]; ps=[]; confs=[]; idxs=[]
        with torch.no_grad():
            for x,y,idx in loader:
                prob=torch.softmax(model(x.to(device)),dim=1); c,p=prob.max(1)
                ys+=y.numpy().tolist(); ps+=p.cpu().numpy().tolist(); confs+=c.cpu().numpy().tolist(); idxs+=idx.numpy().tolist()
        present=sorted(set(ys)|set(ps))
        names=[idx_to_label[i] for i in present]
        macro=f1_score(ys,ps,average='macro',zero_division=0)
        report=classification_report(ys,ps,labels=present,target_names=names,output_dict=True,zero_division=0)
        cm=confusion_matrix(ys,ps,labels=present)
        src=split_df.reset_index(drop=True).iloc[idxs].copy()
        src['true_fine']=[idx_to_label[i] for i in ys]; src['pred_fine']=[idx_to_label[i] for i in ps]
        src['true_coarse']=src['true_fine'].map(FINE_TO_COARSE); src['pred_coarse']=src['pred_fine'].map(FINE_TO_COARSE)
        src['confidence']=confs; src['correct_fine']=src['true_fine']==src['pred_fine']; src['correct_coarse']=src['true_coarse']==src['pred_coarse']
        src.to_csv(out/f'predictions_{split_name}.csv', index=False)
        (out/f'metrics_{split_name}.json').write_text(json.dumps({'macro_f1_fine':macro,'macro_f1_coarse':f1_score(src['true_coarse'],src['pred_coarse'],average='macro',zero_division=0),'report':report}, indent=2))
        fig,ax=plt.subplots(figsize=(12,10)); im=ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(len(names))); ax.set_xticklabels(names,rotation=45,ha='right'); ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        ax.set_title(f'Fine-label confusion ({split_name}) macro_f1={macro:.3f}'); fig.tight_layout(); fig.savefig(out/f'confusion_matrix_{split_name}.png',dpi=160); plt.close(fig)
        print(split_name,'macro_f1_fine',macro,'macro_f1_coarse',f1_score(src['true_coarse'],src['pred_coarse'],average="macro",zero_division=0))
    (out/'labels.json').write_text(json.dumps({'labels':labels,'label_to_idx':label_to_idx,'fine_to_coarse':FINE_TO_COARSE}, indent=2))

if __name__=='__main__': main()
