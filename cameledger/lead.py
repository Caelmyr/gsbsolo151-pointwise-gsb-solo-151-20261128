"""Measured came bands and interruptions in an original transmitted-light view."""

import numpy as np
from scipy.ndimage import binary_dilation, label

from .colour import luminance_from_frame
from .cover import area_mm2, summaries
from .spatial import along_line, image_points, read_polygon, sample
from .values import InputError, finite_list, integer, rounded, value_range


def backlight(frame):
    if frame.metadata.light_mode != "transmitted":
        raise InputError("Choose a photo taken with light transmitted through the glass.")
    return luminance_from_frame(frame)


def scan_line(frame, params):
    points=image_points(params.get("points"),frame.shape,"Came sample line",2,25)
    scale=frame.metadata.mm_per_pixel
    step=value_range(params.get("spacing_mm",scale),"Sample interval in millimetres",.004,300)
    path=along_line(points,step/scale,scale)
    depth=value_range(params.get("maximum_came_luminance",.13),"Upper came luminance limit",.008,.75)
    luma,native=backlight(frame)
    observed,_=sample(luma,native,path.pixels,.98)
    return points,path,luma,native,observed,depth


def runs(mask):
    boundary=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(boundary[::2],boundary[1::2],strict=True)


def measured_bands(values, path, cutoff, came):
    known=np.isfinite(values)
    criterion=(values<=cutoff) if came else (values>cutoff)
    bands=[]
    for first,stop in runs(known & criterion):
        full=bool(first>0 and stop<len(values) and known[first-1] and known[stop])
        length=float(path.distances[stop-1]-path.distances[first])
        span=length
        if full:
            def crossing(a,b):
                fraction=(cutoff-values[a])/(values[b]-values[a])
                return path.distances[a]+fraction*(path.distances[b]-path.distances[a])
            start=float(crossing(first-1,first))
            finish=float(crossing(stop-1,stop))
            span=finish-start
        bands.append({
            "first_station":int(first),"last_station":int(stop-1),"station_count":int(stop-first),
            "first_original_position":finite_list(path.pixels[first],4),
            "last_original_position":finite_list(path.pixels[stop-1],4),
            "span_mm":rounded(span,6),"both_ends_bracketed":full,
            "median_luminance":rounded(np.median(values[first:stop]),6),
        })
    return bands


def _profile_overlay(shape, path, observed):
    marks=np.zeros(shape,dtype=bool)
    x,y=np.rint(path.pixels[observed]).astype(int).T
    marks[y,x]=True
    return marks


def widths(frame,params):
    points,path,luma,native,values,cutoff=scan_line(frame,params)
    known=np.isfinite(values)
    bands=measured_bands(values,path,cutoff,True)
    complete=[row["span_mm"] for row in bands if row["both_ends_bracketed"]]
    trace=_profile_overlay(frame.shape,path,known&(values<=cutoff))
    return {
        "title":"Came width transect","annotation":points.tolist(),
        "statistics":{"stations":len(values),"original_stations":int(known.sum()),"dark_bands":len(bands),
                      "fully_bracketed_bands":len(complete),
                      "median_bracketed_width_mm":rounded(np.median(complete),6) if complete else None},
        "profile":{"offset_mm":finite_list(path.distances,5),"luminance":finite_list(values,6)},
        "bands":bands,"legend":"Widths use independently observed glass readings on both sides of a dark band.",
    }, {"main":np.where(native,luma,np.nan),"support":native,"path":trace}


def interruptions(frame,params):
    points,path,luma,native,values,cutoff=scan_line(frame,params)
    limit=value_range(params.get("maximum_opening_mm",.45),"Largest short interruption in millimetres",.005,300)
    known=np.isfinite(values)
    bands=[run for run in measured_bands(values,path,cutoff,False)
           if run["both_ends_bracketed"] and run["span_mm"]<=limit]
    candidate=np.zeros(len(values),dtype=bool)
    for band in bands:
        candidate[band["first_station"]:band["last_station"]+1]=True
    trace=_profile_overlay(frame.shape,path,candidate)
    return {
        "title":"Light interruptions in came","annotation":points.tolist(),
        "statistics":{"original_stations":int(known.sum()),"candidate_interruptions":len(bands),
                      "candidate_length_mm":rounded(sum(item["span_mm"] for item in bands),6)},
        "profile":{"offset_mm":finite_list(path.distances,5),"luminance":finite_list(values,6)},
        "interruptions":bands,
        "legend":"A candidate interruption has real transmitting samples bracketed by two dark original samples.",
    }, {"main":np.where(native,luma,np.nan),"support":native,"path":trace}


def came_islands(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    luma,native=backlight(frame)
    cutoff=value_range(params.get("maximum_came_luminance",.13),"Dark came cut-off",.008,.75)
    minimum=integer(params.get("minimum_pixels",10),"Minimum came cluster size",2,25000)
    measured=native&region
    labels,num=label(measured&(luma<=cutoff))
    counts=np.bincount(labels.ravel(),minlength=num+1)
    keep=counts>=minimum
    keep[0]=False
    eligible=keep[labels]
    scale=frame.metadata.mm_per_pixel
    details=summaries(labels*eligible,luma,scale,minimum,72)
    border=binary_dilation(~measured)
    for row in details:
        row["touches_unobserved"]=bool(np.any((labels==row["patch"])&border))
    return {
        "title":"Measured came network","annotation":outline.tolist(),
        "statistics":{"came_like_original_pixels":int(eligible.sum()),"measured_pixels":int(measured.sum()),
                      "came_component_count":int(keep.sum()),"came_area_mm2":rounded(area_mm2(eligible.sum(),scale),6)},
        "came_components":details,"legend":"Original dark opaque areas can be either came or dark surface material. Colored panes remain separate observations.",
    }, {"main":np.where(measured,luma,np.nan),"support":measured,"edge":eligible,"uncertain":region&~measured}
