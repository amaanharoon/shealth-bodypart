#!/usr/bin/env python3
"""Download a small sample of DICOM X-ray (DX/CR) images from TCIA (public API).
Saves DICOMs under data/raw/tcia_<collection>_<modality>/.
"""
from __future__ import annotations
import argparse, io, json, os, sys, urllib.parse, urllib.request, zipfile
from pathlib import Path

BASE='https://services.cancerimagingarchive.net/nbia-api/services/v1'

def get_json(endpoint, params):
    url=BASE+endpoint+'?'+urllib.parse.urlencode(params)
    req=urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode('utf-8', errors='ignore'))

def download_series(series_uid, out_dir: Path):
    url=BASE+'/getImage?'+urllib.parse.urlencode({'SeriesInstanceUID': series_uid})
    req=urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=300) as r:
        data=r.read()
    out_dir.mkdir(parents=True, exist_ok=True)
    # response is a zip
    try:
        z=zipfile.ZipFile(io.BytesIO(data))
        z.extractall(out_dir)
        return [str(out_dir / n) for n in z.namelist() if n.lower().endswith('.dcm')]
    except zipfile.BadZipFile:
        # maybe single dicom
        p=out_dir / (series_uid.replace('.','_') + '.dcm')
        p.write_bytes(data)
        return [str(p)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--collection', default='COVID-19-AR')
    ap.add_argument('--modality', default='DX')
    ap.add_argument('--max-series', type=int, default=10)
    ap.add_argument('--max-images', type=int, default=20)
    ap.add_argument('--out', default='data/raw/tcia_covid_dx')
    args=ap.parse_args()
    out=Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    series=get_json('/getSeries', {'Collection':args.collection,'Modality':args.modality})
    print(f'found {len(series)} series for {args.collection} {args.modality}')
    # prefer chest/bodypart examined variety; but just take first N
    n_series=0; n_images=0; manifest=[]
    for s in series:
        if n_series>=args.max_series or n_images>=args.max_images: break
        uid=s.get('SeriesInstanceUID')
        if not uid: continue
        sdir=out / uid.replace('.','_')[:60]
        try:
            files=download_series(uid, sdir)
        except Exception as e:
            print('skip', uid, e); continue
        if not files: continue
        n_series+=1; n_images+=len(files)
        rec={k:s.get(k) for k in ['SeriesInstanceUID','PatientID','StudyInstanceUID','Modality','BodyPartExamined','SeriesDescription','StudyDescription','Collection','ImageCount']}
        rec['files']=files
        manifest.append(rec)
        print('downloaded', n_series, 'series', len(files), 'files', rec.get('BodyPartExamined'), '|', rec.get('SeriesDescription'))
    (out/'manifest.json').write_text(json.dumps({'collection':args.collection,'modality':args.modality,'series':manifest,'n_series':n_series,'n_images':n_images}, indent=2))
    print('total', n_series, 'series', n_images, 'images ->', out)

if __name__=='__main__':
    main()
