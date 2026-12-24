#!/usr/bin/env python3
"""Predict X-ray body part (coarse + fine label) from an image/DICOM.

Outputs coarse+fine predictions, confidence, top-k, and a review flag.
The review flag is important: this baseline can be overconfident on out-of-domain
or ambiguous images (e.g., ankle/leg views seen as generic "Other").
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torchvision import transforms, models
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from shealth_bodypart.dicom_utils import load_image

try:
    import pydicom
except Exception:
    pydicom = None

FINE_TO_COARSE = {
    "Chest":"Chest","CervicalSpine":"Spine","ThoracicSpine":"Spine","LumbarSpine":"Spine",
    "Skull":"Skull","Sinus":"Skull","Pelvis":"Pelvis","Hip":"Pelvis","Shoulder":"Shoulder","Clavicles":"Shoulder",
    "Hand":"Hand","Finger":"Hand","Wrist":"Hand","Forearm":"Hand","Elbow":"Hand","Knee":"Knee",
    "Feet":"Foot","Ankle":"Foot","LowerLeg":"Foot","Abdomen":"Other","Thigh":"Other","Others":"Other"
}

# Map common DICOM BodyPartExamined/description hints to coarse labels.
# Used only as a *sanity signal* (metadata can be wrong/missing).
META_TO_COARSE = {
    "CHEST": "Chest", "THORAX": "Chest", "LUNG": "Chest", "RIB": "Chest",
    "SPINE": "Spine", "CSPINE": "Spine", "TSPINE": "Spine", "LSPINE": "Spine",
    "CERVICAL": "Spine", "THORACIC": "Spine", "LUMBAR": "Spine",
    "SKULL": "Skull", "HEAD": "Skull", "SINUS": "Skull", "CRANIUM": "Skull",
    "PELVIS": "Pelvis", "HIP": "Pelvis",
    "SHOULDER": "Shoulder", "CLAVICLE": "Shoulder", "SCAPULA": "Shoulder",
    "HAND": "Hand", "FINGER": "Hand", "WRIST": "Hand", "FOREARM": "Hand", "ELBOW": "Hand", "ARM": "Hand",
    "KNEE": "Knee",
    "FOOT": "Foot", "FEET": "Foot", "ANKLE": "Foot", "LOWERLEG": "Foot", "LEG": "Foot", "TIBIA": "Foot", "FIBULA": "Foot", "TOE": "Foot",
    "ABDOMEN": "Other",
}

def load_model(model_path, labels, device):
    ckpt=torch.load(model_path, map_location=device)
    model=models.resnet18(weights=None)
    model.fc=nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(ckpt['model_state'])
    model.eval().to(device)
    return model

def predict(model, x, labels, topk=3):
    with torch.no_grad():
        prob=torch.softmax(model(x), dim=1)[0].cpu()
    topk=min(topk, len(labels))
    vals, idxs=torch.topk(prob, k=topk)
    return [{'label': labels[int(i)], 'confidence': float(v)} for v,i in zip(vals, idxs)]

def read_dicom_hints(path: str):
    if pydicom is None:
        return None
    p = Path(path)
    if p.suffix.lower() not in {'.dcm', '.dicom'}:
        # still try if extensionless dicom
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
        except Exception:
            return None
    else:
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True)
        except Exception:
            return None
    hints = {}
    for k in ['BodyPartExamined','StudyDescription','SeriesDescription','Modality','ViewPosition','PhotometricInterpretation']:
        v = getattr(ds, k, None)
        if v is not None:
            hints[k] = str(v)
    return hints or None

def metadata_coarse_guess(hints: dict | None):
    if not hints:
        return None
    text = ' '.join([hints.get('BodyPartExamined',''), hints.get('StudyDescription',''), hints.get('SeriesDescription','')]).upper()
    norm = ''.join(ch for ch in text if ch.isalnum() or ch.isspace())
    tokens = set(norm.replace('_',' ').replace('-',' ').split())
    # direct token match first
    for t in list(tokens):
        if t in META_TO_COARSE:
            return META_TO_COARSE[t]
    # substring fallback
    compact = norm.replace(' ','')
    for k, v in META_TO_COARSE.items():
        if k in compact:
            return v
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--image', required=True, help='Path to .dcm/.png/.jpg')
    # Packaged coarse model; fine-grained model is optional/disabled by default.
    ap.add_argument('--coarse-model', default='models/xray_coarse.pt')
    ap.add_argument('--coarse-labels', default='outputs/xray_coarse_all4/labels.json')
    ap.add_argument('--fine-model', default='')
    ap.add_argument('--fine-labels', default='')
    ap.add_argument('--image-size', type=int, default=224)
    ap.add_argument('--topk', type=int, default=3)
    ap.add_argument('--review-threshold', type=float, default=0.85, help='Flag for manual review below this confidence (or on disagreement/metadata conflict).')
    args=ap.parse_args()

    device=torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if Path(args.coarse_labels).exists():
        coarse_labels=json.load(open(args.coarse_labels))['labels']
    else:
        # Fall back to the label order stored inside the checkpoint.
        coarse_labels=torch.load(args.coarse_model, map_location='cpu', weights_only=False)['labels']
    coarse_model=load_model(args.coarse_model, coarse_labels, device)

    fine_preds=None
    fine_best=None
    fine_note=None
    if args.fine_model and args.fine_labels and Path(args.fine_model).exists() and Path(args.fine_labels).exists():
        fine_labels=json.load(open(args.fine_labels))['labels']
        fine_model=load_model(args.fine_model, fine_labels, device)
    else:
        fine_model=None
        fine_labels=None
        fine_note='Fine-label model not found; showing coarse prediction only.'

    img=load_image(args.image, use_voi_lut=True, window=None)
    tf=transforms.Compose([
        transforms.Resize((args.image_size,args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    x=tf(img).unsqueeze(0).to(device)

    coarse_preds=predict(coarse_model, x, coarse_labels, args.topk)
    coarse_best=coarse_preds[0]

    if fine_model is not None:
        fine_preds=predict(fine_model, x, fine_labels, args.topk)
        fine_best=fine_preds[0]
        fine_mapped=FINE_TO_COARSE.get(fine_best['label'], 'Other')
        agreement = (fine_mapped == coarse_best['label'])
    else:
        fine_mapped=None
        agreement=None

    conf=coarse_best['confidence']
    if conf >= 0.90:
        confidence_level='high'
    elif conf >= 0.70:
        confidence_level='medium'
    else:
        confidence_level='low'

    dicom_hints = read_dicom_hints(args.image)
    meta_guess = metadata_coarse_guess(dicom_hints)

    reasons = []
    needs_review = False
    if conf < args.review_threshold:
        needs_review = True
        reasons.append(f'low_confidence<{args.review_threshold:.2f}')
    if agreement is False:
        needs_review = True
        reasons.append('coarse_fine_disagreement')
    if meta_guess and meta_guess != coarse_best['label']:
        needs_review = True
        reasons.append(f'metadata_suggests_{meta_guess}')
    # Special guard: generic "Other" is often an overconfident failure on underrepresented anatomy (e.g., ankle/leg).
    if coarse_best['label'] == 'Other' and (conf < 0.98 or (meta_guess and meta_guess != 'Other')):
        needs_review = True
        reasons.append('generic_other_prediction')

    suggested = coarse_best['label']
    # If model says generic Other but DICOM metadata points to a concrete body part, surface that as a suggestion.
    if coarse_best['label'] == 'Other' and meta_guess and meta_guess != 'Other':
        suggested = meta_guess

    # Best non-Other alternative (useful when model overconfidently predicts Other).
    alternative = None
    for p in coarse_preds[1:]:
        if p['label'] != coarse_best['label']:
            alternative = {'label': p['label'], 'confidence': round(p['confidence'], 4)}
            break

    # Decision override (transparent): generic 'Other' is a common failure bucket.
    # Prefer a concrete fine-model mapping or DICOM metadata hint when available.
    final_coarse = coarse_best['label']
    final_fine = fine_best['label'] if fine_best else None
    decision_source = 'coarse_model'
    override_reason = None

    def _pick_fine_for_coarse(target_coarse: str):
        """Pick best fine label whose coarse mapping matches target_coarse."""
        for p in (fine_preds or []):
            if FINE_TO_COARSE.get(p['label'], 'Other') == target_coarse:
                return p['label']
        return None

    if coarse_best['label'] == 'Other':
        fine_candidate = None
        if fine_best is not None and fine_mapped and fine_mapped != 'Other' and fine_best['confidence'] >= 0.20:
            fine_candidate = fine_mapped

        if meta_guess and meta_guess != 'Other':
            # Metadata is a strong sanity signal for DICOM; prefer it over a conflicting weak/guessed override.
            if fine_candidate == meta_guess:
                final_coarse = meta_guess
                final_fine = fine_best['label']
                decision_source = 'fine_model_override'
                override_reason = 'coarse predicted generic Other; fine-model mapping agreed with DICOM metadata'
            elif fine_candidate and fine_candidate != meta_guess:
                final_coarse = meta_guess
                final_fine = _pick_fine_for_coarse(meta_guess) or final_fine
                decision_source = 'metadata_override'
                override_reason = f'coarse predicted generic Other; fine-model suggested {fine_candidate} but DICOM metadata suggested {meta_guess}'
                reasons.append(f'fine_metadata_conflict_{fine_candidate}_vs_{meta_guess}')
            else:
                final_coarse = meta_guess
                final_fine = _pick_fine_for_coarse(meta_guess) or final_fine
                decision_source = 'metadata_override'
                override_reason = 'coarse predicted generic Other; used DICOM metadata hint'
        elif fine_candidate:
            final_coarse = fine_candidate
            final_fine = fine_best['label']
            decision_source = 'fine_model_override'
            override_reason = 'coarse predicted generic Other; used fine-model class mapped to coarse'
        elif alternative and alternative['label'] != 'Other':
            # last resort: expose alternative as suggested; keep Other as final but mark review
            suggested = alternative['label']
    # If metadata strongly conflicts with a low/medium confidence non-Other prediction, prefer metadata but mark review.
    elif meta_guess and meta_guess != 'Other' and meta_guess != coarse_best['label'] and conf < 0.90:
        # Don't override strong confident Chest predictions etc. unless clearly conflicting and low confidence.
        final_coarse = meta_guess
        final_fine = _pick_fine_for_coarse(meta_guess) or final_fine
        decision_source = 'metadata_override'
        override_reason = 'image prediction conflicted with DICOM metadata at non-high confidence'
        needs_review = True
        reasons.append(f'override_to_metadata_{meta_guess}')

    if final_coarse != coarse_best['label']:
        needs_review = True
        if override_reason and override_reason not in reasons:
            reasons.append('prediction_overridden')

    result={
        'image': str(args.image),
        'predicted_coarse_label': final_coarse,
        'predicted_fine_label': final_fine,
        'predicted_display': f"{final_coarse} ({final_fine})" if final_fine else final_coarse,
        'confidence': round(conf, 4),
        'confidence_level': confidence_level,
        'needs_review': needs_review,
        'review_reasons': reasons,
        'suggested_label': suggested,
        'decision_source': decision_source,
        'override_reason': override_reason,
        'raw_coarse_prediction': coarse_best['label'],
        'raw_fine_prediction': fine_best['label'] if fine_best else None,
        'alternative_label': alternative,
        'dicom_hints': dicom_hints,
        'metadata_coarse_guess': meta_guess,
        'coarse_topk': [{'label':p['label'],'confidence':round(p['confidence'],4)} for p in coarse_preds],
        'fine_topk': [{'label':p['label'],'confidence':round(p['confidence'],4),'mapped_coarse':FINE_TO_COARSE.get(p['label'],'Other')} for p in (fine_preds or [])],
        'fine_mapped_to_coarse': fine_mapped,
        'coarse_fine_agreement': agreement,
        'notes': [
            'Coarse label is from the coarse X-ray model (hackathon classes).',
            'Fine label is from the 22-class UNIFESP model (sub-label like Ankle/Wrist/CervicalSpine).',
            'When coarse model predicts generic Other, predictor may use fine-model mapping or DICOM metadata hint as a transparent override (marked needs_review).',
            'needs_review=true means do not trust automatically (low confidence, model disagreement, metadata conflict, or generic Other).',
            'Metadata is used only as a sanity signal; it can be missing or wrong.',
        ] + ([fine_note] if fine_note else [])
    }
    print(json.dumps(result, indent=2))

if __name__=='__main__':
    main()
