"""Original relief surface, directional wavelets and local texture evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, sobel

from .colour import centre_spread, local_average, luminance_from_frame
from .cover import summaries
from .spatial import read_polygon
from .store import MissingRecord
from .values import InputError, integer, rounded, value_range


def _samples(plane, valid, radius):
    signed, integrity = local_average(plane, valid, radius)
    sum2, squared_support = local_average(plane * plane, valid, radius)
    return np.sqrt(np.maximum(sum2 - signed ** 2, 0)), integrity & squared_support


def surface_roughness(frame, params):
    polygon, area = read_polygon(params.get("points"), frame.shape)
    plane, valid = luminance_from_frame(frame)
    size = value_range(params.get("radius", 2.4), "Texture footprint radius (px)", 0.7, 35)
    midpoint = value_range(params.get("rough_limit", .04), "Roughness limit", .001, .6)
    minimum = integer(params.get("minimum_pixels", 8), "Minimum patch size", 1, 50000)
    locally, supported = _samples(plane, valid, size)
    measured = area & valid & supported
    floor = np.count_nonzero(measured)
    rough = (locally >= midpoint) & measured
    from scipy.ndimage import label
    pieces, count = label(rough, structure=np.ones((3, 3), dtype=bool))
    rows = summaries(pieces, locally, frame.metadata.mm_per_pixel, minimum)
    return {
        "title":"Surface microtexture",
        "annotation":polygon.tolist(),
        "statistics":{
            "supported_pixels":int(floor),"coarse_pixels":int(rough.sum()),"coarse_patches":int(count),
            "texture_median":rounded(np.median(locally[measured]),5) if floor else None,
        },
        "patches":rows,
        "legend":"Texture is weighted local luminance variation among physically measured pixels.",
    }, {"main":np.where(measured,locally,np.nan),"support":measured,"ripple":rough}


def tensor(gx, gy, support, radius):
    a, av = local_average(gx**2, support, radius, .68)
    b, bv = local_average(gy**2, support, radius, .68)
    cross, cv = local_average(gx*gy, support, radius, .68)
    fit = av & bv & cv
    mag = a + b
    ratio = np.divide(np.hypot(a-b,2*cross),mag,out=np.zeros_like(mag),where=mag>1e-12)
    direction = (np.degrees(np.arctan2(2*cross,a-b))/2+90)%180
    return direction, ratio, fit, mag


def surface_direction(frame, params):
    polygon, outline = read_polygon(params.get("points"), frame.shape)
    field, valid = luminance_from_frame(frame)
    signal_size = value_range(params.get("pre_smooth",1.1),"Edge pre-smoothing",0.55,11.0)
    span = value_range(params.get("radius",4.5),"Direction support radius",1.0,25)
    threshold = value_range(params.get("confidence",.61),"Minimum orientation coherence",0,1)
    smooth, support = local_average(field, valid, signal_size,.84)
    gx = sobel(smooth,axis=1,mode="nearest")/8
    gy = sobel(smooth,axis=0,mode="nearest")/8
    direction, ratio, fitted, mag = tensor(gx,gy,valid & support,span)
    keep = outline & valid & fitted
    solid = keep & (ratio >= threshold) & (mag > .00005)
    raw = direction[solid]
    wrapped = np.mean(np.exp(2j*np.radians(raw))) if len(raw) else complex(np.nan)
    kind = rounded(np.degrees(np.angle(wrapped))/2 % 180) if abs(wrapped) > .025 else None
    bins, edges = np.histogram(raw,np.arange(0,181,15))
    rows = [
        {"start_degrees":int(a), "end_degrees":int(b),"pixels":int(n)}
        for a,b,n in zip(edges[:-1],edges[1:],bins,strict=True)
    ]
    return {
        "title":"Printed structure direction",
        "annotation":polygon.tolist(),
        "statistics":{
            "orientation_degrees":kind,"agreement":rounded(abs(wrapped),4),
            "supported_pixels":int(keep.sum()),"directional_pixels":int(solid.sum()),
        },
        "angular_bands":rows,
        "legend":"Direction follows the visible ripple, in image coordinates modulo 180°.",
    }, {"main":np.where(keep,direction,np.nan),"support":keep,"ripple":solid,"coherence":ratio,"gradient_energy":mag}


@dataclass(frozen=True)
class Window:
    values: np.ndarray
    support: np.ndarray
    requested: int
    selected_pixels: int
    box: list


def trim_selected(field, selection, mask):
    ys, xs = np.where(selection)
    if not len(xs):
        raise InputError("Draw a nonempty analysis window with usable pixels.")
    left,right,top,bottom = int(xs.min()),int(xs.max())+1,int(ys.min()),int(ys.max())+1
    inner = (slice(top,bottom),slice(left,right))
    values, selected, usable = field[inner], selection[inner], mask[inner]
    good = selected & usable
    return Window(values,good,int(good.size),int(good.sum()),[left,top,right,bottom])


def spectral_input(window):
    values = window.values
    keep = window.support
    height,width = values.shape
    if min(height,width) < 12 or max(height,width) > 600:
        raise InputError("Choose a spectral region between 12 and 600 pixels along each dimension.")
    if window.selected_pixels < window.requested * .57:
        raise InputError("Wave spacing needs at least 57% measured support in its bounding region.")
    y,x = np.indices((height,width),dtype=float)
    xx = x/(width-1)-.5
    yy = y/(height-1)-.5
    design = np.column_stack([np.ones(int(keep.sum())),xx[keep],yy[keep]])
    coefficients, _, _, _ = np.linalg.lstsq(design,values[keep],rcond=None)
    plane = coefficients[0]+coefficients[1]*xx+coefficients[2]*yy
    return np.where(keep,values-plane,0)*np.hanning(height)[:,None]*np.hanning(width)[None,:]


def range_peaks(power, dx, dy, choices, low_f, high_f):
    rows, columns = power.shape
    ny,nx = np.meshgrid(dy,dx,indexing="ij")
    distance = np.hypot(nx,ny)
    good = (distance >= low_f) & (distance <= high_f) & ((ny > 1e-12) | ((np.abs(ny)<1e-12) & (nx>0)))
    is_max = power == maximum_filter(power,size=5,mode="wrap")
    peaks = np.argwhere(good & is_max)
    ranked = sorted([tuple(loc) for loc in peaks], key=lambda p: (-float(power[p]), p))
    hits=[]
    total = power[good].sum()
    for y,x in ranked[:choices]:
        d = distance[y,x]
        angle = (np.degrees(np.arctan2(ny[y,x],nx[y,x])) + 90) % 180
        hits.append({
            "cycles_per_pixel":rounded(d,6),"period_pixels":rounded(1/d,3),"direction_degrees":rounded(angle,2),
            "fraction":rounded(power[y,x]/total,6) if total else None,
        })
    return hits, float(total)


def ripple_spectrum(frame, params):
    polygon, area = read_polygon(params.get("points"),frame.shape)
    field, valid = luminance_from_frame(frame)
    crop = trim_selected(field,area,valid)
    min_scale = value_range(params.get("minimum_cycle_pixels",4),"Minimum spacing (px)",2,100)
    max_scale = value_range(params.get("maximum_cycle_pixels",50),"Maximum spacing (px)",3,350)
    if max_scale <= min_scale:
        raise InputError("The maximum wave spacing must exceed the minimum.")
    samples = spectral_input(crop)
    spectrum = np.fft.fft2(samples)
    magnitude = np.abs(spectrum)**2
    sy,sx = samples.shape
    picks, energy = range_peaks(magnitude,np.fft.fftfreq(sx),np.fft.fftfreq(sy),6,1/max_scale,1/min_scale)
    for row in picks:
        row["period_mm"] = rounded(row["period_pixels"] * frame.metadata.mm_per_pixel,5)
    valid_crop = area & valid
    return {
        "title":"Glass texture spacing spectrum", "annotation":polygon.tolist(),
        "statistics":{
            "supported_pixels":crop.selected_pixels,"transform_energy":rounded(energy,5),
            "dominant_period_mm":picks[0]["period_mm"] if picks and energy > 1e-8 else None,
            "dominant_direction_degrees":picks[0]["direction_degrees"] if picks and energy > 1e-8 else None,
        },
        "peaks":picks, "window":crop.box,
        "legend":"A detrended window gives candidate image spacings. Reported values use the imported pixel scale.",
    }, {"main":np.where(valid_crop,field,np.nan),"support":valid_crop,"selection":area}


def edge_density(frame, params):
    polygon, selected = read_polygon(params.get("points"),frame.shape)
    radius = value_range(params.get("radius",2.5),"Contrast footprint",.6,20)
    floor = value_range(params.get("threshold",.07),"Minimum edge strength",.001,.85)
    field, valid = luminance_from_frame(frame)
    base, stay = local_average(field,valid,radius,.8)
    strength = np.hypot(sobel(base,axis=0,mode="nearest")/8,sobel(base,axis=1,mode="nearest")/8)
    keep = selected & valid & stay
    features = keep & (strength>floor)
    subset = strength[keep]
    return {
        "title":"Image edge density","annotation":polygon.tolist(),
        "statistics":{
            "supported_pixels":int(keep.sum()), "strong_edge_pixels":int(features.sum()),
            "edge_fraction":rounded(features.sum()/max(1,keep.sum()),5),
            "typical_edge":rounded(np.median(subset),5) if len(subset) else None,
        },
        "legend":"Gradient magnitude with smoothing over detector support.",
    }, {"main":np.where(keep,strength,np.nan),"support":keep,"edge":features}


# ---------------------------------------------------------------------------
# Rolled texture spacing alignment: factory pitch checked against two rows.
# ---------------------------------------------------------------------------

ALIGNMENT_MODES = ("coverage", "prominence")
POLARITIES = ("bright_peak", "dark_valley")


def _alignment_rows(params, height):
    rows = []
    for label in ("row_a", "row_b"):
        rows.append(integer(params.get(label), label.replace("_", " "), 0, height - 1))
    if rows[0] == rows[1]:
        raise InputError("Choose two different original-image rows to cross-check the spacing.")
    return rows


def _expected_columns(origin, pitch, left, right):
    """Columns at a single origin plus equal factory steps, kept inside the box."""
    count = int(np.floor((right - 1 - origin) / pitch)) + 1
    raw = np.rint(origin + np.arange(max(count, 0)) * pitch).astype(int)
    columns = []
    for col in raw:
        if col < left or col >= right:
            continue
        if columns and col == columns[-1]:
            continue
        columns.append(int(col))
    return columns


def _centre_reading(field, valid, row, col, left, right):
    """Luminance of the centre and its immediate neighbours on one row."""
    if col <= left or col >= right - 1 or not (valid[row, col - 1:col + 2].all()):
        return None
    centre = float(field[row, col])
    left_value = float(field[row, col - 1])
    right_value = float(field[row, col + 1])
    return centre, left_value, right_value


def _classify_centre(reading, polarity, contrast):
    if reading is None:
        return {"measured": False, "is_centre": False, "left_contrast": None,
                "right_contrast": None, "centre_luminance": None}
    centre, left_value, right_value = reading
    if polarity == "bright_peak":
        left_gap = centre - left_value
        right_gap = centre - right_value
    else:
        left_gap = left_value - centre
        right_gap = right_value - centre
    return {
        "measured": True,
        "is_centre": bool(left_gap >= contrast and right_gap >= contrast),
        "left_contrast": rounded(left_gap, 5),
        "right_contrast": rounded(right_gap, 5),
        "centre_luminance": rounded(centre, 5),
    }


def _pitch_alignment(field, valid, area, box, rows, origin, pitch, polarity, contrast):
    left, top, right, bottom = box
    columns = _expected_columns(origin, pitch, left, right)
    if len(columns) < 3:
        raise InputError("The rectangle must contain at least three expected texture centres at this spacing.")
    centres = []
    weakest = None
    confirmed = 0
    centre_mask = np.zeros(field.shape, dtype=bool)
    for col in columns:
        inside = bool(area[rows[0], col] and area[rows[1], col])
        readings = [
            _centre_reading(field, valid, row, col, left, right) for row in rows
        ]
        details = [_classify_centre(reading, polarity, contrast) for reading in readings]
        # Every expected column still inside the rectangle needs an original
        # sample on both rows, including the first and last counted centre.
        has_originals = all(detail["measured"] for detail in details) and inside
        is_centre = has_originals and all(detail["is_centre"] for detail in details)
        if is_centre:
            confirmed += 1
            centre_mask[rows[0], col] = True
            centre_mask[rows[1], col] = True
            bound = min(
                min(detail["left_contrast"], detail["right_contrast"]) for detail in details
            )
            weakest = bound if weakest is None else min(weakest, bound)
        centres.append({
            "column": col,
            "inside_rectangle": inside,
            "row_a": details[0],
            "row_b": details[1],
            "measured_both_rows": has_originals,
            "confirmed_centre": is_centre,
        })
    return {
        "pitch_pixels": rounded(pitch, 3),
        "origin_column": int(origin),
        "polarity": polarity,
        "contrast_floor": rounded(contrast, 5),
        "expected_centres": len(columns),
        "confirmed_centres": confirmed,
        "weakest_centre_contrast": rounded(weakest, 5) if weakest is not None else None,
        "columns": [int(col) for col in columns],
        "row_a_columns": [int(col) for col in columns],
        "row_b_columns": [int(col) for col in columns],
        "centres": centres,
        "centre_mask": centre_mask,
    }


def rolled_texture_alignment(frame, params):
    polygon, area = read_polygon(params.get("points"), frame.shape)
    field, valid = luminance_from_frame(frame)
    crop = trim_selected(field, area, valid)
    left, top, right, bottom = crop.box
    if bottom - top < 2:
        raise InputError("The rectangle must cover at least two image rows.")
    rows = _alignment_rows(params, frame.shape[0])
    for row in rows:
        if not (top <= row < bottom):
            raise InputError("Both checked rows must lie inside the drawn rectangle.")
    origin = integer(params.get("origin_column"), "Starting column", 0, frame.shape[1] - 1)
    if not (left <= origin < right):
        raise InputError("The starting column must lie inside the drawn rectangle.")
    near_pitch = value_range(params.get("near_pitch_pixels"), "Near factory spacing (px)", 1.0, 600.0)
    far_pitch = value_range(params.get("far_pitch_pixels"), "Far factory spacing (px)", 1.0, 600.0)
    if abs(near_pitch - far_pitch) < 1e-9:
        raise InputError("Enter two distinct factory spacing grades.")
    contrast = value_range(params.get("minimum_contrast"), "Minimum side contrast", 0.0005, 1.0)
    polarity = params.get("polarity", "bright_peak")
    if polarity not in POLARITIES:
        raise InputError("Texture centre polarity must be bright_peak or dark_valley.")
    mode = params.get("preference", "coverage")
    if mode not in ALIGNMENT_MODES:
        raise InputError("The spacing preference must be coverage or prominence.")
    alignments = [
        _pitch_alignment(field, valid, area, crop.box, rows, origin, pitch, polarity, contrast)
        for pitch in (near_pitch, far_pitch)
    ]
    eligible = [item for item in alignments if item["confirmed_centres"] >= 3]
    if mode == "coverage":
        eligible.sort(key=lambda item: (-item["confirmed_centres"],
                                        -(item["weakest_centre_contrast"] or -1.0),
                                        item["pitch_pixels"]))
    else:
        eligible.sort(key=lambda item: (-(item["weakest_centre_contrast"] or -1.0),
                                        -item["confirmed_centres"], item["pitch_pixels"]))
    chosen = eligible[0] if eligible else None
    chosen_mask = chosen["centre_mask"] if chosen is not None else np.zeros(field.shape, dtype=bool)
    alignments.sort(key=lambda item: item["pitch_pixels"])
    for item in alignments:
        item.pop("centre_mask")
    statistics = {
        "supported_pixels": crop.selected_pixels,
        "checked_rows": rows,
        "origin_column": origin,
        "preference": mode,
        "usable_alignment": chosen is not None,
        "adopted_pitch_pixels": chosen["pitch_pixels"] if chosen else None,
        "adopted_confirmed_centres": chosen["confirmed_centres"] if chosen else None,
        "adopted_weakest_contrast": chosen["weakest_centre_contrast"] if chosen else None,
    }
    return {
        "title": "Rolled texture spacing alignment",
        "annotation": polygon.tolist(),
        "statistics": statistics,
        "window": crop.box,
        "pitch_alignments": alignments,
        "adopted": {
            "pitch_pixels": chosen["pitch_pixels"],
            "origin_column": chosen["origin_column"],
            "polarity": chosen["polarity"],
            "minimum_contrast": chosen["contrast_floor"],
            "rows": rows,
            "columns": chosen["columns"],
        } if chosen else None,
        "legend": ("Each factory spacing is tested from one starting column on both original rows; "
                   "a counted centre needs measured neighbours and the required contrast on both sides of both rows."),
    }, {"main": np.where(area & valid, field, np.nan), "support": area & valid,
        "selection": area, "texture_centre": chosen_mask}


# ---------------------------------------------------------------------------
# Surface microtexture with an adopted-spacing bright ridge recheck.
# ---------------------------------------------------------------------------

def _adopted_spacing(store, workspace_id, params):
    ref = params.get("spacing_result_id")
    if ref in (None, ""):
        return None
    result_id = ref if isinstance(ref, str) else ""
    try:
        result = store.find_result(result_id)
    except MissingRecord as exc:
        raise InputError("Choose a saved rolled texture spacing result from this survey.") from exc
    if result.workspace_id != workspace_id:
        raise InputError("Choose a saved rolled texture spacing result from this survey.")
    if result.operation != "spacing-align":
        raise InputError("The referenced finding must be a saved rolled texture spacing alignment.")
    adopted = result.report.get("adopted")
    if not isinstance(adopted, dict):
        raise InputError("The saved spacing finding has no adopted spacing grade.")
    return result, adopted


def ridge_microtexture(store, workspace_id, frame, params):
    report, arrays = surface_roughness(frame, params)
    polygon, area = read_polygon(params.get("points"), frame.shape)
    field, valid = luminance_from_frame(frame)
    reference = _adopted_spacing(store, workspace_id, params)
    ridge_mask = np.zeros(frame.shape, dtype=bool)
    centre_mask = np.zeros(frame.shape, dtype=bool)
    ridge_check = None
    if reference is not None:
        saved, adopted = reference
        half_width = integer(params.get("ridge_half_width", 3), "Ridge shoulder half-width (px)", 1, 60)
        ridge_contrast = value_range(params.get("ridge_contrast", .04),
                                     "Ridge brightness margin", .0005, 1.0)
        row = integer(params.get("ridge_row"), "Ridge check row", 0, frame.shape[0] - 1)
        centre_column = integer(params.get("ridge_centre_column"),
                                "Saved texture centre column", 0, frame.shape[1] - 1)
        if not area[row, centre_column]:
            raise InputError("The saved texture centre column must lie inside the drawn cell.")
        if centre_column not in adopted.get("columns", []):
            raise InputError("Choose one of the measured centre columns stored in the adopted spacing grade.")
        if adopted.get("polarity") != "bright_peak":
            raise InputError("A bright ridge recheck needs a bright-peak adopted spacing grade.")
        positions = [
            ("left_shoulder", centre_column - half_width),
            ("texture_centre", centre_column),
            ("right_shoulder", centre_column + half_width),
        ]
        samples = []
        all_measured = True
        for label, col in positions:
            inside = 0 <= col < frame.shape[1] and bool(area[row, col])
            measured = inside and bool(valid[row, col])
            all_measured &= measured
            samples.append({
                "role": label, "column": int(col), "row": int(row),
                "measured": measured,
                "luminance": rounded(float(field[row, col]), 5) if measured else None,
            })
        centre_value = samples[1]["luminance"]
        margins = {}
        brighter_both = False
        if all_measured:
            margins = {
                sample["role"]: rounded(centre_value - sample["luminance"], 5)
                for sample in samples if sample["role"] != "texture_centre"
            }
            brighter_both = all(margin >= ridge_contrast for margin in margins.values())
        rough_limit = float(params.get("rough_limit", .04))
        rough_enough = report["statistics"]["texture_median"] is not None and \
            report["statistics"]["texture_median"] >= rough_limit
        confirmed = bool(all_measured and brighter_both)
        if confirmed:
            ridge_mask[row, centre_column] = True
        centre_mask[row, centre_column] = all_measured
        if not confirmed:
            if not all_measured:
                reason = "unconfirmed_missing_original"
            elif not brighter_both:
                reason = "unconfirmed_single_or_no_shoulder"
            else:
                reason = "unconfirmed"
        else:
            reason = "confirmed_bright_ridge"
        ridge_check = {
            "spacing_result_id": saved.id,
            "adopted_pitch_pixels": adopted.get("pitch_pixels"),
            "row": int(row),
            "centre_column": int(centre_column),
            "shoulder_half_width_px": int(half_width),
            "required_brightness_margin": rounded(ridge_contrast, 5),
            "roughness_sufficient": bool(rough_enough),
            "all_positions_measured": bool(all_measured),
            "brighter_than_both_shoulders": bool(brighter_both),
            "status": "confirmed_bright_ridge" if confirmed else reason,
            "samples": samples,
            "centre_margins": margins,
        }
        report["ridge_check"] = ridge_check
        report["ridge_samples"] = samples
        report["statistics"]["ridge_status"] = ridge_check["status"]
    arrays["texture_centre"] = centre_mask
    arrays["bright_ridge"] = ridge_mask
    return report, arrays
