#!/usr/bin/env python3
"""Generate synthetic foot/ankle X-ray-like PNGs for quick model sanity tests.
Not real medical data. Used only to exercise the pipeline.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

W,H=512,512
rng=np.random.default_rng(42)
out=Path('data/raw/generated_foot_xrays')
out.mkdir(parents=True, exist_ok=True)

def base_bg():
    x=np.linspace(0,1,W)
    y=np.linspace(0,1,H)[:,None]
    g=(40 + 70*(1-((x-0.5)**2 + (y-0.5)**2)*1.2)).clip(0,255)
    img=g*np.ones((H,W))
    img+=rng.normal(0,6,img.shape)
    return img

def draw_bone(draw, pts, width, fill=210):
    draw.line(pts, fill=fill, width=width, joint='curve')

def blur_noise(arr, blur=1.2):
    img=Image.fromarray(arr.clip(0,255).astype(np.uint8)).convert('L')
    img=img.filter(ImageFilter.GaussianBlur(blur))
    arr=np.array(img).astype(np.float32)
    arr+=rng.normal(0,4,arr.shape)
    return Image.fromarray(arr.clip(0,255).astype(np.uint8)).convert('RGB')

def save(arr, name):
    p=out/name
    blur_noise(arr).save(p)
    print(p)

# 1 ankle AP
img=base_bg(); d=ImageDraw.Draw(Image.fromarray(img.astype(np.uint8))); 
# draw on PIL layer
layer=Image.fromarray(img.astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
d.rectangle([230,40,275,360], fill=210) # tibia
d.rectangle([290,80,325,360], fill=190) # fibula
d.ellipse([210,340,340,430], fill=205) # talus
d.rectangle([200,420,360,470], fill=170) # calcaneus shadow
save(np.array(layer), '01_ankle_ap.png')

# 2 ankle lateral
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
d.rectangle([210,30,280,320], fill=210)
d.ellipse([180,300,360,390], fill=200)
d.polygon([(160,380),(360,420),(340,500),(120,470)], fill=185)
d.polygon([(250,360),(420,300),(450,340),(300,410)], fill=170)
save(np.array(layer), '02_ankle_lateral.png')

# 3 foot AP
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
for i,x in enumerate([150,200,250,300,350]):
    d.rectangle([x,120,x+28,330], fill=200-i*3)
    for j,y in enumerate([90,65,45]):
        d.rectangle([x+3,120-y-j*25,x+25,120-y-j*25+22], fill=210)
for x,y,w,h in [(170,330,40,40),(210,340,45,45),(255,345,45,45),(300,335,40,40)]:
    d.ellipse([x,y,x+w,y+h], fill=185)
save(np.array(layer), '03_foot_ap.png')

# 4 foot oblique
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
for i,(x,ang) in enumerate([(160, -10),(210,-5),(260,0),(310,5),(355,10)]):
    x0=x+i*2
    d.polygon([(x0,120),(x0+28,130),(x0+18,340),(x0-10,330)], fill=200)
    d.rectangle([x0-2,70,x0+20,120], fill=210)
    d.rectangle([x0+2,40,x0+18,70], fill=215)
d.ellipse([190,320,360,420], fill=180)
save(np.array(layer), '04_foot_oblique.png')

# 5 foot lateral
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
d.polygon([(120,360),(420,320),(430,360),(130,410)], fill=190) # metatarsals mass
d.ellipse([90,340,200,430], fill=200) # calcaneus
d.rectangle([170,200,230,360], fill=210) # tibia
d.polygon([(200,340),(320,280),(360,300),(240,380)], fill=175)
for i in range(5):
    d.rectangle([360+i*10,300+i*8,395+i*10,330+i*8], fill=210)
save(np.array(layer), '05_foot_lateral.png')

# 6 toes forefoot
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
for i,x in enumerate([110,170,240,310,380]):
    d.rectangle([x,220,x+30,420], fill=200)
    for j in range(3):
        yy=220-j*45
        h=38 if j<2 else 30
        d.rectangle([x+2,yy-h,x+28,yy], fill=215-j*5)
save(np.array(layer), '06_toes_forefoot.png')

# 7 calcaneus heel axial
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
d.ellipse([140,180,380,360], fill=205)
d.ellipse([170,210,350,330], fill=170)
d.rectangle([230,120,290,200], fill=195)
save(np.array(layer), '07_calcaneus_heel.png')

# 8 ankle mortise
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
d.rectangle([210,30,285,330], fill=210)
d.rectangle([300,120,340,340], fill=185)
d.ellipse([200,320,350,410], fill=205)
d.arc([195,315,355,415],0,180,fill=240,width=3)
save(np.array(layer), '08_ankle_mortise.png')

# 9 lower leg + ankle
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
d.rectangle([220,10,270,390], fill=210)
d.rectangle([300,60,335,390], fill=190)
d.ellipse([210,380,340,450], fill=200)
d.rectangle([200,440,350,500], fill=160)
save(np.array(layer), '09_lower_leg_ankle.png')

# 10 foot DP
layer=Image.fromarray(base_bg().astype(np.uint8)).convert('L'); d=ImageDraw.Draw(layer)
for i,x in enumerate([140,195,255,315,370]):
    d.rectangle([x,140,x+30,340], fill=198)
    d.rectangle([x+4,95,x+26,140], fill=210)
    d.rectangle([x+6,60,x+24,95], fill=215)
    if i<4: d.rectangle([x+8,35,x+22,60], fill=218)
for i,(x,y) in enumerate([(165,340),(215,350),(260,355),(305,345),(340,335)]):
    d.ellipse([x,y,x+45,y+45], fill=180)
save(np.array(layer), '10_foot_dp.png')
