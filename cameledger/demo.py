"""Generate explicitly synthetic stained-glass camera views for practice."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .colour import linear_to_srgb
from .frame import Frame, Scene


TRAINING_SOURCE="cameledger-panel-cl22-v1"
TRAINING_LABEL="Panel CL-22 · Synthetic transmitted and surface views"
WIDTH,HEIGHT=460,302


def pane_raster():
    shapes=Image.new("L",(WIDTH,HEIGHT),0)
    draw=ImageDraw.Draw(shapes)
    draw.rectangle((24,33,435,268),fill=6)
    draw.polygon([(24,33),(229,33),(229,150),(24,147)],fill=1)
    draw.polygon([(230,33),(435,33),(435,149),(230,150)],fill=3)
    draw.polygon([(24,149),(229,151),(229,251),(24,251)],fill=2)
    draw.polygon([(230,151),(435,149),(435,251),(230,251)],fill=4)
    draw.ellipse((171,90,289,208),fill=5,outline=0,width=5)
    draw.line([(229,94),(230,206)],fill=0,width=5)
    draw.line([(24,148),(173,148)],fill=0,width=4)
    draw.line([(287,148),(435,148)],fill=0,width=4)
    draw.line([(228,33),(228,90)],fill=0,width=5)
    draw.line([(229,208),(229,251)],fill=0,width=5)
    draw.rectangle((22,32,437,268),outline=0,width=5)
    draw.rectangle((35,251,423,256),fill=0)
    for left,right in ((110,115),(215,222),(329,336)):
        draw.rectangle((left,251,right,256),fill=6)
    return np.asarray(shapes)


def photo(cells, backlit, alternate=False):
    through=np.array([( .014,.014,.018),(.16,.48,.74),(.20,.64,.44),(.84,.43,.13),
                      (.73,.25,.43),(.78,.64,.22),(.62,.64,.56)])
    surface=np.array([(.16,.15,.13),(.12,.20,.25),(.13,.24,.19),(.32,.24,.16),
                      (.25,.13,.19),(.31,.27,.18),(.19,.20,.17)])
    y,x=np.indices(cells.shape)
    ripple=.028*np.sin(x*.29+np.cos(y*.17))+.017*np.cos(x*.089+y*.13)
    # A factory rolled rib: one fixed 22 px pitch and one shared origin column,
    # strong enough that exact peak columns clear a small immediate-neighbour margin.
    rib_phase=(x-70)/22.0
    rolled_rib=.06*(1.0-4.0*np.abs(rib_phase-np.round(rib_phase)))
    factor=np.where(cells!=0,1+ripple+rolled_rib,1.0)
    image=(through if backlit else surface)[cells]*factor[...,None]
    if not backlit:
        at=np.zeros(cells.shape,dtype=bool)
        for a,b in ((230,150),(229,208),(230,91),(173,148),(287,148),(229,253)):
            at|=((x-a)**2+(y-b)**2)<=12
        image[at]=(.69,.675,.64)
        haze=((x-318)/26)**2+((y-199)/18)**2<=1
        image[haze]=(.46,.45,.44)
    if alternate:
        image=.94*image+.014
    figure=Image.fromarray(linear_to_srgb(np.clip(image,0,1)))
    draw=ImageDraw.Draw(figure)
    draw.text((20,9),"CL-22 / STAINED GLASS COUPON",fill=(161,150,138))
    for x in range(30,438,16):
        draw.line((x,274,x,278),fill=(149,137,122))
    return np.asarray(figure)


def survey_frames():
    material=pane_raster()
    start=datetime(2026,11,16,12,15,tzinfo=timezone.utc)
    results=[]
    for i,(name,mode,is_backlit) in enumerate([
        ("CL-22 · Transmitted","transmitted",True),
        ("CL-22 · Reflected","reflected",False),
        ("CL-22 · Transmitted repeat","transmitted",True),
        ("CL-22 · Raking flash","raking",False),
    ]):
        support=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i in (2,3):
            support[114:129,346:362]=False
        metadata=Scene.read({
            "name":name,"captured_at":(start+timedelta(minutes=i*3)).isoformat(),
            "instrument":"Synthetic panel camera","orientation":"upright","light_mode":mode,
            "glass_style":"leaded","panel_face":"interior","mm_per_pixel":.02,
            "notes":"Procedural stained glass practice coupon, shown under known synthetic illumination.",
        },synthetic=True)
        results.append(Frame(photo(material,is_backlit,i>=2),support,metadata))
    return results
