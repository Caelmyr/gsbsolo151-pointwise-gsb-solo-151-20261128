"""Workbench operation metadata, dispatch and numerical reproduction."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import colour, colour_change, cover, contours, inlets, lead, lighting, lineaments, mosaic, patch_grid, native_check, objects, optical_quality, panes, quality, reflectance, registration, render, routes, scale, texture, transects
from .store import hash_data, json_text
from .values import InputError, mapping, record_id, sequence


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    minimum: int
    maximum: int
    drawing: str
    handler: object
    defaults: dict
    layer: str | None
    unit: str
    store_args: bool = False

    def public(self):
        return {
            "title": self.title, "group": self.group, "minimum": self.minimum,
            "maximum": self.maximum, "drawing": self.drawing, "defaults": self.defaults,
            "layer": self.layer, "unit": self.unit,
        }


TOOLS = OrderedDict([
    ("came-width", Operation("Came width transect", "Lead framework", 1, 1, "line", lead.widths,
                              {"maximum_came_luminance":.13,"spacing_mm":.02}, "path", "mm")),
    ("lead-gaps", Operation("Light interruptions in came", "Lead framework", 1, 1, "line", lead.interruptions,
                             {"maximum_came_luminance":.13,"spacing_mm":.02,"maximum_opening_mm":.45}, "path", "mm")),
    ("came-network", Operation("Measured came network", "Lead framework", 1, 1, "polygon", lead.came_islands,
                                {"maximum_came_luminance":.13,"minimum_pixels":10}, "edge", "linear luma")),
    ("pane-islands", Operation("Transmitted pane islands", "Glass and came", 1, 1, "polygon", panes.pane_islands,
                                {"minimum_glass_luminance":.20,"minimum_pixels":15}, "selection", "mm²")),
    ("pane-colour", Operation("Pane transmitted colour", "Glass and came", 1, 1, "polygon", panes.pane_glow,
                               {"minimum_glass_luminance":.20,"minimum_native_fraction":.89,"minimum_colour_chroma":12}, "selection", "Lab")),
    ("pane-border", Operation("Pane border measurements", "Glass and came", 1, 1, "polygon", panes.edge_support,
                               {"minimum_clear_luminance":.22,"edge_margin_mm":.04}, "edge", "mm")),
    ("solder-light", Operation("Solder light check", "Lead framework", 2, 2, "point", lighting.solder_light,
                                {"radius":1,"maximum_transmitted":.16,"minimum_reflected":.41,"minimum_cue_share":.4}, "glint", "linear luma")),
    ("solder-islands", Operation("Reflected solder candidates", "Lead framework", 1, 1, "polygon", lighting.reflected_joint_islands,
                                  {"minimum_brightness":.47,"minimum_local_rise":.13,"minimum_pixels":5}, "glint", "linear luma")),
    ("pane-haze", Operation("Glazing haze comparison", "Glass and came", 2, 2, "polygon", lighting.surface_haze,
                             {"minimum_haze_strength":.12,"maximum_transmission":.48,"maximum_reflected_chroma":13}, "unusual", "linear luma")),
    ("transect", Operation("Cross-boundary profile", "Glass and came", 1, 1, "line", transects.transect,
                          {"spacing_mm": .012, "half_width_mm": .024, "cobalt_glass_threshold": .02, "min_change": .019}, "edge", "relative cue")),
    ("boundary-compare", Operation("Compare boundary transects", "Glass and came", 2, 2, "line", transects.boundary_difference,
                               {"second_shift_x":0,"second_shift_y":0,"cobalt_glass_threshold":.02,"half_width_mm":.024}, None, "relative cue")),
    ("channel", Operation("Glass patch continuity", "Glass and came", 1, 1, "pair", inlets.check_channel,
                         {"cobalt_glass_threshold":.018}, "path", "relative cue")),
    ("basin", Operation("Connected cobalt glass regions", "Glass and came", 1, 1, "polygon", inlets.classify_basins,
                       {"cobalt_glass_threshold":.025,"minimum_pixels":14}, "cobalt_glass", "relative cue")),
    ("section-point", Operation("Panel spot evidence check", "Glass and came", 1, 1, "point", transects.section_pin,
                              {"radius":1,"threshold":.02}, None, "relative cue")),
    ("area", Operation("Glass panel area ledger", "Glass and came", 1, 1, "polygon", cover.area_ledger,
                      {"warm_floor":.10,"blue_floor":.06,"minimum_cover":.75}, "amber_glass", "magenta cue")),
    ("classify", Operation("Material by reference colour", "Glass and came", 1, 1, "polygon", cover.classify_cover,
                          {"distance_cutoff":5,"ambiguity":1.1}, "uncertain", "colour score")),
    ("support", Operation("Original coverage gaps", "Glass and came", 1, 1, "polygon", cover.survey_gap,
                         {"reliable_margin_mm":.12}, "gaps", "mm")),
    ("patch", Operation("Colour patch readings", "Photometry", 1, 1, "polygon", colour.patch_colour,
                       {"maximum_chroma":10.5}, "unusual", "L*")),
    ("neutral", Operation("Neutral-panel balance", "Photometry", 1, 1, "polygon", colour.neutral_balance,
                         {"gain_limit":1.55}, "clipping", "L*")),
    ("exposure", Operation("Broad exposure consistency", "Photometry", 1, 1, "polygon", colour.exposure_falloff,
                          {"radius":12,"limit":.18}, "shade", "relative luma")),
    ("tone", Operation("Image tone clipping", "Photometry", 1, 1, "none", render.histogram_review,
                      {"palette":"relief","low":.06,"high":.55}, None, "linear luma")),
    ("glint", Operation("Specular glint", "Photometry", 1, 1, "polygon", reflectance.glint_map,
                       {"light_limit":.65,"departure":.17,"minimum_pixels":6}, "glint", "linear luma")),
    ("shadow", Operation("Shadow interpretation", "Photometry", 1, 1, "polygon", reflectance.shadows,
                        {"reference_radius":12,"shadow_ratio":.67,"blue_change":.19}, "shade", "relative luma")),
    ("hue", Operation("Local hue departure", "Photometry", 1, 1, "polygon", reflectance.glare_gradient,
                     {"radius":4.2,"minimum":.15}, "unusual", "degrees")),
    ("registration", Operation("Repeat scan registration", "Repeat examination", 2, 2, "none", registration.registration_report,
                               {"model":"translation","shift_x":0,"shift_y":0}, None, "linear luma")),
    ("light-compare", Operation("Paired image luminance", "Repeat examination", 2, 2, "polygon", registration.paired_light,
                               {"model":"translation","shift_x":0,"shift_y":0,"delta_light":.12}, "selection", "linear luma difference")),
    ("overlay", Operation("Optical layer overlay", "Repeat examination", 2, 2, "none", registration.overlay_payload,
                         {"shift_x":0,"shift_y":0,"weight":.5}, None, "linear luma")),
    ("lab-pair", Operation("Matched photo colour change", "Repeat examination", 2, 2, "polygon", colour_change.matched_lab,
                          {"model":"translation","shift_x":0,"shift_y":0,"minimum_delta":8}, "unusual", "ΔE Lab")),
    ("overlap", Operation("Adjacent fragment overlap", "Repeat examination", 2, 9, "none", mosaic.assemble_survey,
                         {"max_conflict":.12,"feather_px":10}, "uncertain", "linear luma")),
    ("texture", Operation("Surface microtexture", "Surface detail", 1, 1, "polygon", texture.surface_roughness,
                         {"radius":2.4,"rough_limit":.04}, "ripple", "local luma departure")),
    ("texture-ridge", Operation("Surface microtexture ridge check", "Surface detail", 1, 1, "polygon", texture.ridge_microtexture,
                         {"radius":2.4,"rough_limit":.04,"ridge_half_width":3,"ridge_contrast":.04},
                         "ripple", "local luma departure", store_args=True)),
    ("direction", Operation("Printed structure direction", "Surface detail", 1, 1, "polygon", texture.surface_direction,
                           {"confidence":.61,"radius":4.5}, "ripple", "degrees")),
    ("spectrum", Operation("Glass texture spacing spectrum", "Surface detail", 1, 1, "polygon", texture.ripple_spectrum,
                          {"minimum_cycle_pixels":4,"maximum_cycle_pixels":50}, "selection", "linear luma")),
    ("spacing-align", Operation("Rolled texture spacing alignment", "Surface detail", 1, 1, "polygon", texture.rolled_texture_alignment,
                               {"near_pitch_pixels":20,"far_pitch_pixels":24,"minimum_contrast":.01,
                                "preference":"coverage","polarity":"bright_peak"},
                               "selection", "linear luma")),
    ("edge-density", Operation("Image edge density", "Surface detail", 1, 1, "polygon", texture.edge_density,
                              {"radius":2.5,"threshold":.07}, "edge", "local luma gradient")),
    ("scale", Operation("Panel scale cross-check", "Scale", 1, 1, "none", scale.scale_crosscheck,
                       {"min_coverage":.88,"relative_tolerance":.055}, "path", "linear luma")),
    ("known-area", Operation("Known-area calibration check", "Scale", 1, 1, "polygon", scale.polygon_scale,
                            {"reference_area_mm2":.55,"minimum_coverage":.75}, "selection", "linear luma")),
    ("distance", Operation("Measured section distance", "Scale", 1, 1, "line", scale.distance_read,
                          {"spacing_mm":.012}, None, "linear luma")),
    ("objects", Operation("Measured footprint shapes", "Glass and came", 1, 1, "polygon", objects.outlines,
                          {"descriptor":"cobalt_glass","threshold":.041,"min_pixels":12}, "selection", "relative cue")),
    ("margin", Operation("Footprint inner support", "Glass and came", 1, 1, "polygon", objects.footprint_core,
                         {"descriptor":"cobalt_glass","margin_mm":.048}, "selection", "mm")),
    ("cover-grid", Operation("Panel-square cover", "Glass and came", 1, 1, "polygon", patch_grid.cover_grid,
                             {"spacing_mm":.16,"minimum_support":.73}, "cobalt_glass", "fraction")),
    ("square-colour", Operation("Panel-square colour agreement", "Glass and came", 1, 1, "polygon", patch_grid.patch_consistency,
                               {"spacing_mm":.16,"departure":12}, "unusual", "Lab distance")),
    ("edges", Operation("Connected image edges", "Surface detail", 1, 1, "polygon", lineaments.measured_edge_network,
                        {"strong_edge":.082,"near_edge":.026,"smoothing":1.2}, "edge", "luma gradient")),
    ("landmarks", Operation("Panel landmark density", "Surface detail", 1, 1, "polygon", lineaments.survey_distinctness,
                            {"footprint_px":9,"strong":.05}, "selection", "gradient interaction")),
    ("flatness", Operation("Flat target consistency", "Photometry", 1, 1, "polygon", quality.flatness_grid,
                          {"cell_px":24,"maximum_deviation":.09}, "uncertain", "linear luma")),
    ("focus", Operation("Optical focus field", "Photometry", 1, 1, "polygon", quality.focus_grid,
                       {"cell_px":32,"minimum_structure":.025}, "uncertain", "relative support")),
    ("edge-resolution", Operation("Optical edge resolution", "Photometry", 1, 1, "pair", optical_quality.inspect_edge,
                                  {"half_width_px":6.5,"minimum_contrast":.10}, "selection", "linear luma")),
    ("symmetry", Operation("Opposite-side contrast", "Photometry", 1, 1, "polygon", quality.symmetry_check,
                           {"delta_light":.065}, "uncertain", "linear luma")),
    ("contours", Operation("Luminance contour paths", "Surface detail", 1, 1, "polygon", contours.draw_contours,
                           {"smoothing":.85}, "path", "linear luma")),
    ("route", Operation("Continuous sample trace", "Glass and came", 1, 1, "pair", routes.photo_route,
                       {"maximum_cobalt_glass_cue":.027,"minimum_clearance_mm":.028}, "path", "mm")),
    ("clearance", Operation("Boundary clearance profile", "Glass and came", 1, 1, "pair", routes.line_of_sight,
                           {"min_clearance_mm":.024}, None, "mm")),
    ("transport", Operation("Portable photo fidelity", "Photometry", 1, 1, "none", native_check.transport,
                           {"delta_limit":.05}, "unusual", "Lab distance")),
    ("colour-variation", Operation("Local colour variability", "Photometry", 1, 1, "polygon", native_check.contextual_colour_spread,
                                  {"averaging":3.5,"limit":5}, "unusual", "Lab chroma")),
])


def known_operation(name):
    if not isinstance(name, str) or name not in TOOLS:
        raise InputError("Choose an available measurement operation.")
    return TOOLS[name]


def compute(store, workspace_id, operation, capture_ids, parameters):
    tool = known_operation(operation)
    frame_ids = [
        record_id(item, "capture")
        for item in sequence(capture_ids, "Selected captures", tool.minimum, tool.maximum)
    ]
    if len(set(frame_ids)) != len(frame_ids):
        raise InputError("Choose different captures for this comparison.")
    handles = [store.find_capture(key, workspace_id) for key in frame_ids]
    frames = [store.load_frame(handle) for handle in handles]
    options = dict(tool.defaults)
    options.update(mapping(parameters, "Measurement parameters"))
    if tool.store_args:
        report, arrays = tool.handler(store, workspace_id, *frames, options)
    elif tool.maximum > 2:
        report, arrays = tool.handler(frames, options)
    else:
        report, arrays = tool.handler(*frames, options)
    if np.asarray(arrays["main"]).shape != frames[0].shape:
        raise RuntimeError("An operation returned a plane outside its reference coordinate grid.")
    report["unit"] = tool.unit
    report["default_layer"] = tool.layer
    source = [
        {"id": handle.id, "name": handle.measurement.name, "capture_time": handle.measurement.captured_at}
        for handle in handles
    ]
    report["captures"] = source
    return handles, options, report, arrays


def compare_planes(expected, current):
    features = []
    for name in sorted(set(expected) | set(current)):
        a = expected.get(name)
        b = current.get(name)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            features.append({"plane": name, "match": False, "reason": "Plane dimensions, data type or name changed."})
        elif np.array_equal(a, b, equal_nan=True):
            features.append({"plane": name, "match": True, "size": list(a.shape)})
        else:
            finite = np.isfinite(a) & np.isfinite(b)
            unequal_support = np.count_nonzero(np.isfinite(a) != np.isfinite(b))
            deviation = np.abs(a[finite].astype(float) - b[finite].astype(float))
            features.append(
                {
                    "plane": name, "match": False, "max_abs_change": float(deviation.max()) if len(deviation) else None,
                    "different_support": int(unequal_support), "size": list(a.shape),
                }
            )
    return features


def reproduce(store, result):
    store.verify_result_sources(result)
    expected = store.load_result_arrays(result)
    _, _, report, arrays = compute(store, result.workspace_id, result.operation, result.captures, result.params)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value for key, value in arrays.items()
    }
    files = compare_planes(expected, normalized)
    same_report = json_text(report) == json_text(result.report)
    return {
        "match": same_report and all(plane["match"] for plane in files),
        "report_match": same_report,
        "current_report_hash": hash_data(json_text(report).encode()),
        "stored_report_hash": hash_data(json_text(result.report).encode()),
        "compared_planes": files,
    }
