"""Render clearly synthetic transmitted-light and surface images of a laid paper fragment."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .colour import linear_to_srgb
from .frame import Frame, Scene


TRAINING_SOURCE = "foliotrace-ft6-synthetic-laid-v1"
TRAINING_LABEL = "Folio FT-6 · Synthetic laid-paper fragment"
WIDTH, HEIGHT = 454, 286


def watermark_image():
    relief=Image.new("L",(WIDTH,HEIGHT),0)
    brush=ImageDraw.Draw(relief)
    brush.ellipse((156,91,248,181),outline=246,width=4)
    brush.ellipse((171,109,234,161),outline=221,width=3)
    brush.line([(202,86),(202,190),(225,201),(248,201)],fill=228,width=4)
    brush.line([(179,142),(187,122),(202,113),(216,124),(224,141)],fill=221,width=3)
    brush.line([(177,151),(226,151)],fill=197,width=3)
    return np.asarray(relief,dtype=float)/255


def render_sheet(index):
    rng=np.random.default_rng(23318)
    y,x=np.indices((HEIGHT,WIDTH))
    right=424+2*np.sin(y*.12)+1.6*np.sin(y*.32)+np.cos(y*.71)
    shape=(x>=22+np.sin(y*.33))&(x<=right)&(y>=31+np.cos(x*.10))&(y<=242+2*np.sin(x*.18))
    fields=np.empty((HEIGHT,WIDTH,3),dtype=float)
    fields[:]=(.031,.027,.021)
    chain=np.zeros(shape.shape)
    for center in (63,119,181,247,312,368,414):
        offset=x-center-.45*np.sin(y*.07+center)
        chain=np.maximum(chain,np.exp(-(offset/.8)**2))
    seed=y-.21*np.sin(x*.026)
    laid=np.exp(-((seed-6*np.round(seed/6))/.75)**2)
    grain=.010*rng.normal(size=shape.shape)+.022*np.sin(x*.15+y*.15)+.014*np.sin(y*.46)
    base=np.array([.46,.395,.315])+grain[...,None]
    if index in (0,2):
        base+=(.064*laid+.255*chain+.184*watermark_image())[...,None]
    else:
        base+=(.021*laid+.032*chain+.036*watermark_image())[...,None]
    for _ in range(23):
        cx,cy=rng.integers(38,409),rng.integers(46,227)
        dot=(((x-cx)/rng.integers(2,5))**2+((y-cy)/rng.integers(2,4))**2<=1)
        base[dot]*=.42
    crease=x-276-.11*(y-120)
    if index==1:
        base[np.abs(crease)<=1.6]*=.48
        base[(crease>1.6)&(crease<4)]+=(.23,.22,.16)
    elif index==2:
        blot=((x-336)/11)**2+((y-181)/9)**2<1
        base[blot]*=.86
    elif index==3:
        base+=.038*np.sin(x*.018+y*.030)[...,None]
    fields[shape]=base[shape]
    return linear_to_srgb(fields)


def photo(index):
    image=Image.fromarray(render_sheet(index))
    draw=ImageDraw.Draw(image)
    draw.text((23,10),"FT-6 / SYNTHETIC LAID-PAPER FRAGMENT",fill=(171,180,165))
    for x in range(28,429,16):
        draw.line((x,258,x,263 if x%32==28 else 260),fill=(174,176,155))
    draw.line((28,265,428,265),fill=(135,148,140))
    return np.asarray(image)


def survey_frames():
    started=datetime(2026,11,20,10,20,tzinfo=timezone.utc)
    captures=[]
    for index,(label,light) in enumerate([
        ("FT-6 · Transmitted paper","transmitted"),
        ("FT-6 · Raking surface","raking"),
        ("FT-6 · Transmission repeat","transmitted"),
        ("FT-6 · Reflected surface","reflected"),
    ]):
        support=np.ones((HEIGHT,WIDTH),dtype=bool)
        if index in (2,3):
            support[79:90,332:346]=False
        metadata=Scene.read({
            "name":label,"captured_at":(started+timedelta(minutes=5*index)).isoformat(),
            "instrument":"Synthetic transmitted-light camera","orientation":"upright","light_mode":light,
            "paper_kind":"laid","page_face":"recto","mm_per_pixel":.25,
            "notes":"Procedural training fragment. Visible marks are not a determination of the paper maker.",
        },synthetic=True)
        captures.append(Frame(photo(index),support,metadata))
    return captures
