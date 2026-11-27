"""Native pane coverage, translucent regions and exposed side evidence."""

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, find_objects, label

from .colour import rgb_lab
from .cover import area_mm2, share
from .lead import backlight
from .spatial import distance_to_invalid, read_polygon
from .values import integer, rounded, value_range


def pane_islands(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    signal,mask=backlight(frame)
    cutoff=value_range(params.get("minimum_glass_luminance",.20),"Minimum glass transmission",.025,.95)
    minimum=integer(params.get("minimum_pixels",15),"Smallest useful original pane",2,50000)
    actual=mask&region
    labels,count=label(actual&(signal>=cutoff))
    counts=np.bincount(labels.ravel(),minlength=count+1)
    original=np.zeros(frame.shape,dtype=bool)
    uncertainty=binary_dilation(~actual)
    scale=frame.metadata.mm_per_pixel
    pieces=find_objects(labels)
    panes=[]
    for key in sorted(np.flatnonzero(counts[1:]>=minimum)+1,key=lambda i:-counts[i])[:100]:
        block=pieces[key-1]
        member=labels[block]==key
        original[block]|=member
        local=signal[block][member]
        yy,xx=np.nonzero(member)
        complete=not bool(uncertainty[block][member].any())
        panes.append({"id":int(key),"centre":[rounded(xx.mean()+block[1].start,4),rounded(yy.mean()+block[0].start,4)],
                      "glass_area_mm2":rounded(area_mm2(counts[key],scale),6),
                      "original_pixels":int(counts[key]),"median_luminance":rounded(np.median(local),5),
                      "closed_within_original_view":complete})
    return {
        "title":"Transmitted pane islands","annotation":outline.tolist(),
        "statistics":{"indicated_panes":len(panes),"fully_measured_panes":sum(pane["closed_within_original_view"] for pane in panes),
            "original_pixels":int(actual.sum()),"pane_original_pixels":int(original.sum())},
        "pane_islands":panes,"legend":"Transmitting islands separated by areas that are dark or unmeasured. Completeness describes measured borders.",
    }, {"main":np.where(actual,signal,np.nan),"support":actual,"selection":original,"uncertain":region&~actual}


def pane_glow(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    source,mask=backlight(frame)
    threshold=value_range(params.get("minimum_glass_luminance",.20),"Minimum useful glass transmission",.025,.95)
    required=value_range(params.get("minimum_native_fraction",.89),"Required original pane coverage",.12,1)
    minimum=value_range(params.get("minimum_colour_chroma",12),"Minimum native chroma",.1,100)
    available=region&mask
    transmitting=available&(source>=threshold)
    lab=rgb_lab(frame.rgb)
    chroma=np.hypot(lab[...,1],lab[...,2])
    strong=transmitting&(chroma>=minimum)
    coverage=available.sum()/max(1,int(region.sum()))
    reliable=bool(transmitting.any() and coverage>=required)
    colors=lab[transmitting]
    return {
        "title":"Pane transmitted colour","annotation":outline.tolist(),
        "statistics":{"original_area_pixels":int(available.sum()),"transmitted_pixels":int(transmitting.sum()),
                      "strong_colour_pixels":int(strong.sum()),"measured_fraction":rounded(coverage,6),
                      "median_lab":[rounded(x,4) for x in np.median(colors,axis=0)] if len(colors) else None},
        "decision":{"usable":reliable,"reason":"The marked pane has enough original transmitted light." if reliable else
                    "The original pane coverage or transmission is too small."},
    }, {"main":np.where(transmitting,chroma,np.nan),"support":transmitting,"selection":strong,"uncertain":region&~available}


def edge_support(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    signal,actual=backlight(frame)
    cutoff=value_range(params.get("minimum_clear_luminance",.22),"Minimum actual pane transmission",.025,.95)
    requested=value_range(params.get("edge_margin_mm",.04),"Minimum native border margin",0,50)
    side=region&~binary_erosion(region)
    reflecting=region&actual&(signal>=cutoff)
    distance=distance_to_invalid(reflecting,frame.metadata.mm_per_pixel)
    names=[("detector_edge",side&~actual),("transmitting_edge",side&reflecting),
           ("opaque_supported_edge",side&actual&~reflecting)]
    rows=[{"code":name,"source_pixels":int(mask.sum()),"fraction_of_border":share(mask.sum(),side.sum())} for name,mask in names]
    stable=reflecting&(distance>=requested)
    return {
        "title":"Pane border measurements","annotation":outline.tolist(),
        "statistics":{"native_margin_pixels":int(stable.sum()),"measured_border_px":int((side&actual).sum()),
            "window_border_size":int(side.sum()),"weak_inner_clear_px":int((reflecting&~stable).sum())},
        "border_states":rows,
    }, {"main":np.where(region&actual,distance,np.nan),"support":region&actual,"selection":stable,
        "edge":side&actual,"uncertain":region&~actual}
