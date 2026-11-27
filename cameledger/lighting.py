"""Independent reflected-light and transmitted-light evidence at a glass panel."""

import numpy as np
from scipy.ndimage import label

from .colour import hue_and_chroma, local_average, luminance_from_frame
from .cover import area_mm2, share, summaries
from .lead import backlight
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


def aligned_modes(transmitted, reflected):
    if transmitted.shape!=reflected.shape or abs(transmitted.metadata.mm_per_pixel/reflected.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use two already aligned panel photos at the same source scale.")
    if reflected.metadata.light_mode not in ("raking","reflected"):
        raise InputError("The second source must show the reflected or raking-light surface.")
    first,mask1=backlight(transmitted)
    second,mask2=luminance_from_frame(reflected)
    return first,second,mask1,mask2


def solder_light(first,second,params):
    transmitted,reflected,original_t,original_r=aligned_modes(first,second)
    x=integer(params.get("x",first.shape[1]//2),"Original column",0,first.shape[1]-1)
    y=integer(params.get("y",first.shape[0]//2),"Original row",0,first.shape[0]-1)
    radius=integer(params.get("radius",1),"Square inspection half-size (px)",0,20)
    dark=value_range(params.get("maximum_transmitted",.16),"Maximum backlit came luminance",.005,.7)
    light=value_range(params.get("minimum_reflected",.41),"Minimum reflected evidence brightness",.01,.98)
    minimum=value_range(params.get("minimum_support",.86),"Minimum paired source support",.08,1)
    visible=value_range(params.get("minimum_cue_share",.40),"Required share of each observed cue",.02,1)
    xx,yy=np.meshgrid(np.arange(first.shape[1]),np.arange(first.shape[0]))
    region=(np.abs(xx-x)<=radius)&(np.abs(yy-y)<=radius)
    supported=region&original_t&original_r
    opaque=supported&(transmitted<=dark)
    bright=supported&(reflected>=light)
    count=int(supported.sum())
    amount=count/int(region.sum())
    t_ratio=int(opaque.sum())/max(1,count)
    r_ratio=int(bright.sum())/max(1,count)
    usable=bool(count and amount>=minimum and t_ratio>=visible and r_ratio>=visible)
    return {
        "title":"Solder light check","annotation":[[x,y]],
        "statistics":{"requested_pixels":int(region.sum()),"paired_original_pixels":count,
                      "paired_fraction":rounded(amount,6),"backlit_opaque_px":int(opaque.sum()),
                      "reflected_bright_px":int(bright.sum()),
                      "median_transmitted_linear":rounded(np.median(transmitted[supported]),6) if count else None,
                      "median_reflected_linear":rounded(np.median(reflected[supported]),6) if count else None},
        "decision":{"usable":usable,"reason":"Original images meet the separate opacity and brightness checks." if usable else
                    "Coverage, opacity or reflected light is insufficient."},
        "legend":"This spot reports two optical observations. A reflective surface signal does not identify metal composition.",
    }, {"main":np.where(supported,transmitted,np.nan),"support":supported,"selection":opaque,
        "glint":bright,"uncertain":region&~supported,"reflected_light":np.where(supported,reflected,np.nan)}


def reflected_joint_islands(frame,params):
    if frame.metadata.light_mode not in ("raking","reflected"):
        raise InputError("Choose a reflected or raking-light photo of the joint surface.")
    outline,region=read_polygon(params.get("points"),frame.shape)
    level=value_range(params.get("minimum_brightness",.47),"Minimum reflected joint luminance",.01,.98)
    contrast=value_range(params.get("minimum_local_rise",.13),"Minimum rise above local glass light",.005,.85)
    smallest=integer(params.get("minimum_pixels",5),"Minimum observed joint pixels",2,20000)
    signal,measured=luminance_from_frame(frame)
    average,valid=local_average(signal,measured,5,.83)
    actual=region&valid&measured
    response=signal-average
    labels,count=label(actual&(signal>=level)&(response>=contrast))
    counts=np.bincount(labels.ravel(),minlength=count+1)
    keep=counts>=smallest
    keep[0]=False
    candidates=keep[labels]
    return {
        "title":"Reflected solder candidates","annotation":outline.tolist(),
        "statistics":{"illuminated_original_px":int(actual.sum()),"distinct_candidate_regions":int(keep.sum()),
                      "bright_joint_area_mm2":rounded(area_mm2(candidates.sum(),frame.metadata.mm_per_pixel),6)},
        "candidate_islands":summaries(labels*candidates,response,frame.metadata.mm_per_pixel,smallest,80),
    }, {"main":np.where(actual,response,np.nan),"support":actual,"glint":candidates,"uncertain":region&~actual}


def surface_haze(first,second,params):
    trans,ref,actual_t,actual_r=aligned_modes(first,second)
    outline,region=read_polygon(params.get("points"),first.shape)
    minimum=value_range(params.get("minimum_haze_strength",.12),"Minimum surface lightness rise",.005,.83)
    maximum=value_range(params.get("maximum_transmission",.48),"Maximum transmitted brightness for a haze candidate",.02,.95)
    max_chroma=value_range(params.get("maximum_reflected_chroma",13),"Maximum surface chroma",.2,90)
    _, _, detail=hue_and_chroma(second.rgb)
    known=region&actual_t&actual_r
    rise=ref-trans
    apparent=known&(rise>=minimum)&(trans<=maximum)&(detail<=max_chroma)
    return {
        "title":"Glazing haze comparison","annotation":outline.tolist(),
        "statistics":{"paired_original_px":int(known.sum()),"possible_haze_px":int(apparent.sum()),
                      "possible_haze_share":share(apparent.sum(),known.sum()),"missing_original_px":int((region&~known).sum())},
        "legend":"A brighter low-chroma surface and low original transmission indicate possible scattering.",
    }, {"main":np.where(known,rise,np.nan),"support":known,"unusual":apparent,"uncertain":region&~known}
