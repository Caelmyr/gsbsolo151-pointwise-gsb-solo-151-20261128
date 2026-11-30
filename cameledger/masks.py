"""Dual straight-grille mask sheet over an original horizontal transmitted-light section.

Two vertical, non-transmitting straight grilles (A and B) are fitted over one
original camera grid.  Each grille carries a single integer scale: with the
original image column 0 as the scale zero, choosing an origin blocks
``tooth_width`` consecutive columns there and repeats the tooth every
``period`` columns in both directions.  One scale serves every pane; the sheet
cannot tune a grille separately for individual panes.

A pane column stays open ("exposed") only when both grilles leave it clear.
The same sheet is used again at verification: the original pane column ranges
are re-measured on the re-opened transmitted capture with the saved luminance
threshold, then re-tested against the saved floors.
"""

import numpy as np
from scipy.ndimage import binary_dilation

from .lead import scan_line
from .values import InputError, finite_list, integer, rounded


DEFAULT_SECTION = [[45, 253], [412, 253]]


def _grille_spec(params, letter, default_period, default_origin):
    period = integer(params.get(f"grille_{letter.lower()}_period", default_period),
                     f"Grille {letter} period", 2, 10000)
    width = integer(params.get(f"grille_{letter.lower()}_tooth_width", 2),
                    f"Grille {letter} tooth width", 1, period)
    origin = integer(params.get(f"grille_{letter.lower()}_origin", default_origin),
                     f"Grille {letter} scale origin", 0, period - 1)
    return {"name": letter, "period": period, "tooth_width": width, "origin": origin}


def blocked_columns(columns, spec):
    """True for columns covered by this grille's opaque teeth."""
    return (np.asarray(columns, dtype=np.int64) - spec["origin"]) % spec["period"] < spec["tooth_width"]


def _bright_runs(columns, transmitting):
    runs = []
    start = None
    for index, is_bright in enumerate(transmitting):
        if is_bright and start is None:
            start = index
        elif not is_bright and start is not None:
            runs.append((int(columns[start]), int(columns[index - 1])))
            start = None
    if start is not None:
        runs.append((int(columns[start]), int(columns[-1])))
    return runs


def _observed_section(frame, params):
    points, path, _luma, _native, observed, cutoff = scan_line(frame, params)
    if abs(path.pixels[0, 1] - path.pixels[-1, 1]) > 0.01:
        raise InputError("The mask sheet uses the original horizontal section; draw a level line.")
    finite = np.isfinite(observed)
    if not finite.all():
        missing = sorted({int(round(x)) for x in path.pixels[~finite, 0]})
        raise InputError(
            "Original columns are missing from the transmitted capture: "
            + ", ".join(str(col) for col in missing[:40])
            + (" …" if len(missing) > 40 else "")
            + ". Retake the panel photo so the full original section is measured."
        )
    columns = np.rint(path.pixels[:, 0]).astype(np.int64)
    return columns, observed, cutoff


def _window_rows(columns, observed, cutoff, spec_a, spec_b, minimum_cells, expected_ranges=None):
    blocked_a = blocked_columns(columns, spec_a)
    blocked_b = blocked_columns(columns, spec_b)
    transmitting = observed > cutoff
    detected_runs = _bright_runs(columns, transmitting)
    if expected_ranges is not None:
        saved_ranges = [(int(left), int(right)) for left, right in expected_ranges]
        if detected_runs != saved_ranges:
            raise InputError(
                "The re-measured pane windows no longer match the saved original column ranges "
                f"(saved {saved_ranges}, now {detected_runs}). Re-photograph on the same original grid."
            )
    windows = []
    present = set(columns.tolist())
    for index, (left, right) in enumerate(detected_runs, start=1):
        inside = (columns >= left) & (columns <= right)
        window_cols = columns[inside]
        missing = [int(col) for col in range(left, right + 1) if col not in present]
        if missing:
            raise InputError(
                f"Pane window {index} original column(s) "
                + ", ".join(str(col) for col in missing) + " are not measured; retake these columns."
            )
        open_mask = inside & ~blocked_a & ~blocked_b
        exposed = [int(col) for col in columns[open_mask]]
        teeth_a = [int(col) for col in window_cols[blocked_a[inside]]]
        teeth_b = [int(col) for col in window_cols[blocked_b[inside]]]
        windows.append({
            "window": index,
            "first_original_column": int(left),
            "last_original_column": int(right),
            "original_columns": int(right - left + 1),
            "exposed_columns": exposed,
            "exposed_cells": len(exposed),
            "grille_a_blocked_columns": teeth_a,
            "grille_b_blocked_columns": teeth_b,
            "meets_minimum": len(exposed) >= minimum_cells,
        })
    if not windows:
        raise InputError("The selected section shows no transmitting pane columns above the saved threshold.")
    return windows


def _origin_options(columns, observed, cutoff, spec_a, spec_b, minimum_cells):
    transmitting = observed > cutoff
    runs = _bright_runs(columns, transmitting)
    options = []
    for origin_a in range(spec_a["period"]):
        trial_a = dict(spec_a, origin=origin_a)
        for origin_b in range(spec_b["period"]):
            trial_b = dict(spec_b, origin=origin_b)
            blocked_a = blocked_columns(columns, trial_a)
            blocked_b = blocked_columns(columns, trial_b)
            counts = []
            for left, right in runs:
                inside = (columns >= left) & (columns <= right)
                counts.append(int(np.count_nonzero(inside & ~blocked_a & ~blocked_b)))
            if any(count < minimum_cells for count in counts):
                continue
            total = sum(counts)
            spread = max(counts) - min(counts)
            options.append({
                "grille_a_origin": origin_a, "grille_b_origin": origin_b,
                "exposed_per_window": counts, "total_exposed": total,
                "window_spread": spread,
            })
    return options


def _pareto_frontier(options):
    frontier = []
    for candidate in options:
        dominated = any(
            other is not candidate
            and other["total_exposed"] >= candidate["total_exposed"]
            and other["window_spread"] <= candidate["window_spread"]
            and (other["total_exposed"] > candidate["total_exposed"]
                 or other["window_spread"] < candidate["window_spread"])
            for other in options
        )
        if not dominated:
            frontier.append(candidate)
    return sorted(frontier, key=lambda item: (-item["total_exposed"], item["window_spread"],
                                              item["grille_a_origin"], item["grille_b_origin"]))


def _equivalent_adjustments(options, selected):
    return [
        {
            "grille_a_origin": item["grille_a_origin"],
            "grille_b_origin": item["grille_b_origin"],
            "exposed_per_window": list(item["exposed_per_window"]),
            "total_exposed": item["total_exposed"],
            "window_spread": item["window_spread"],
        }
        for item in options
        if item["exposed_per_window"] == selected["exposed_per_window"]
        and item["total_exposed"] == selected["total_exposed"]
        and item["window_spread"] == selected["window_spread"]
    ]


def _section_planes(shape, row, columns, observed, cutoff, spec_a, spec_b, windows):
    luma_plane = np.full(shape, np.nan, dtype=np.float32)
    support = np.zeros(shape, dtype=bool)
    support[row, columns] = True
    luma_plane[row, columns] = observed
    bright = observed > cutoff
    open_cols = set()
    for pane in windows:
        open_cols.update(pane["exposed_columns"])
    exposed = np.zeros(shape, dtype=bool)
    teeth = np.zeros(shape, dtype=bool)
    blocked_a = blocked_columns(columns, spec_a)
    blocked_b = blocked_columns(columns, spec_b)
    for index, col in enumerate(columns):
        if bright[index] and int(col) in open_cols:
            exposed[row, int(col)] = True
        if blocked_a[index] or blocked_b[index]:
            teeth[row, int(col)] = True
    # Widen the single-row evidence so the saved overlay remains visible.
    footprint = binary_dilation(support, iterations=2)
    exposed = binary_dilation(exposed, iterations=2) & footprint
    teeth = binary_dilation(teeth, iterations=2) & footprint
    return {"main": luma_plane, "support": support, "mask_teeth": teeth, "exposed_cells": exposed}


def _line_row(params):
    points = np.asarray(params.get("points") or DEFAULT_SECTION, dtype=float)
    return int(round(float(points[0, 1])))


def _sheet_parameters(params):
    spec_a = _grille_spec(params, "A", 6, 0)
    spec_b = _grille_spec(params, "B", 7, 0)
    minimum_cells = integer(params.get("minimum_cells_per_window", 3),
                            "Minimum exposed cells per pane", 1, 10000)
    total_floor = integer(params.get("required_total_exposed", 0),
                          "Required total exposed cells", 0, 1000000)
    spread_limit = integer(params.get("allowed_window_spread", 1000000),
                           "Allowed pane-to-pane spread", 0, 1000000)
    return spec_a, spec_b, minimum_cells, total_floor, spread_limit


def _build_report(frame, params, expected_ranges=None):
    spec_a, spec_b, minimum_cells, total_floor, spread_limit = _sheet_parameters(params)
    columns, observed, cutoff = _observed_section(frame, params)
    row = _line_row(params)
    windows = _window_rows(columns, observed, cutoff, spec_a, spec_b, minimum_cells, expected_ranges)
    options = _origin_options(columns, observed, cutoff, spec_a, spec_b, minimum_cells)
    frontier = _pareto_frontier(options)
    selected_counts = [pane["exposed_cells"] for pane in windows]
    selected = {
        "grille_a_origin": spec_a["origin"], "grille_b_origin": spec_b["origin"],
        "exposed_per_window": selected_counts,
        "total_exposed": sum(selected_counts),
        "window_spread": (max(selected_counts) - min(selected_counts)) if selected_counts else 0,
    }
    adjustments = _equivalent_adjustments(options, selected)
    each_floor = all(pane["meets_minimum"] for pane in windows)
    total_ok = selected["total_exposed"] >= total_floor
    spread_ok = selected["window_spread"] <= spread_limit
    replay = expected_ranges is not None
    if replay:
        failures = [
            phrase for phrase, ok in (
                (f"each pane needs at least {minimum_cells} open cell(s)", each_floor),
                (f"total needs at least {total_floor} open cell(s)", total_ok),
                (f"pane spread must be at most {spread_limit}", spread_ok),
            ) if not ok
        ]
        decision = {
            "usable": not failures,
            "reason": (
                "The re-mounted mask reproduces the saved per-pane floors, total and spread on the original ranges."
                if not failures else "The re-mounted mask fails the saved sheet: " + "; ".join(failures)
            ),
            "checks": {
                "minimum_cells_per_window": each_floor,
                "required_total_exposed": total_ok,
                "allowed_window_spread": spread_ok,
                "original_ranges_match": True,
            },
        }
    else:
        feasible = len(options) > 0
        decision = {
            "usable": feasible and each_floor,
            "reason": (
                "The selected origins keep every pane at or above its minimum."
                if each_floor else
                f"At least one pane has fewer than the required {minimum_cells} open cells; choose another scale origin."
            ),
            "checks": {
                "minimum_cells_per_window": each_floor,
                "required_total_exposed": total_ok,
                "allowed_window_spread": spread_ok,
                "original_ranges_match": True,
            },
        }
    report = {
        "title": "Dual straight-grille mask sheet",
        "annotation": finite_list(np.asarray(params.get("points") or DEFAULT_SECTION, dtype=float), 3),
        "statistics": {
            "section_row": row,
            "luminance_threshold": rounded(cutoff, 5),
            "pane_windows": len(windows),
            "grille_a_period": spec_a["period"], "grille_a_tooth_width": spec_a["tooth_width"],
            "grille_a_origin": spec_a["origin"],
            "grille_b_period": spec_b["period"], "grille_b_tooth_width": spec_b["tooth_width"],
            "grille_b_origin": spec_b["origin"],
            "minimum_cells_per_window": minimum_cells,
            "required_total_exposed": total_floor,
            "allowed_window_spread": spread_limit,
            "total_exposed": selected["total_exposed"],
            "window_spread": selected["window_spread"],
            "feasible_scale_choices": len(options),
        },
        "grilles": [spec_a, spec_b],
        "windows": windows,
        "scale_options": frontier,
        "equivalent_adjustments": adjustments,
        "selected": selected,
        "decision": decision,
        "legend": (
            "A pane column counts as open only when both opaque grilles leave it clear. "
            "Each grille has one integer origin measured from original column 0 and repeats at its own period."
        ),
    }
    arrays = _section_planes(frame.shape, row, columns, observed, cutoff, spec_a, spec_b, windows)
    return report, arrays


def dual_grille_mask(frame, params):
    """Plan a two-grille mask sheet on one transmitted-light section."""
    return _build_report(frame, params)


def verify_mask_sheet(frame, params, saved_report):
    """Re-mount a saved sheet on a fresh transmitted capture and re-run its checks."""
    saved_ranges = [
        (pane["first_original_column"], pane["last_original_column"])
        for pane in saved_report["windows"]
    ]
    replay_params = dict(params)
    replay_params.setdefault("points", saved_report.get("annotation") or DEFAULT_SECTION)
    return _build_report(frame, replay_params, expected_ranges=saved_ranges)
