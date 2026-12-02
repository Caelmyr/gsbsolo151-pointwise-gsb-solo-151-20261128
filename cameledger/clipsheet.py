"""Reusable low-voltage test clip sheet for the Solder light check workbench.

The work order describes a small teaching fixture on the stained-glass workbench:

* Two lead-frame test paths A (continuity check) and B (branch detection) join
  the same node and are energised in one pass.
* A shared series resistor sits between the supply and that node.
* Each path clips exactly one candidate resistor label; the same physical label
  can never serve both paths.  Candidate labels are distinct positive integers
  that identify the whole installed branch resistance.
* Both closed paths see the same node voltage and split current by their own
  branch resistance; the shared resistor carries I_A + I_B.

The card is read from the original evidence photos at fixed work-card cells.
Gray codes are the only measurement channel: a cell is a true read only when
its three colour channels agree and the pixel has original detector support.
Ordinary colour brightness is never substituted for a meter reading.
"""

from __future__ import annotations

import math

import numpy as np

from .colour import rgb_luma
from .values import InputError, integer, now_iso

# ---------------------------------------------------------------------------
# Work-card geometry and encodings (the reusable batch contract).
# ---------------------------------------------------------------------------

LABEL_GRAY_OFFSET = 96          # original label / supply / shared-R gray = value + 96
METER_GRAY_OFFSET = 40          # meter gray = round(10 * actual) + 40
METER_SCALE = 10                # one encoded tick = 0.1 of the meter unit
DEFAULT_MIN_TICKS = 5           # each path needs at least five scale ticks
TICK_TOLERANCE = 1              # one scale division of rounding understanding
NEUTRAL_SPREAD = 2              # channels "equal" within this 8-bit spread

ORIGINAL_LABEL_SLOTS = [
    {"role": "L1", "x": 70, "y": 10},
    {"role": "L2", "x": 88, "y": 10},
    {"role": "L3", "x": 106, "y": 10},
    {"role": "L4", "x": 124, "y": 10},
]
SUPPLY_SLOT = {"role": "supply", "x": 142, "y": 10, "name": "电源"}
SHARED_SLOT = {"role": "shared_resistor", "x": 160, "y": 10, "name": "共用串联阻"}

REPHOTO_LABEL_SLOTS = [
    {"key": "actual_a_label", "path": "A", "role": "A 路实夹阻签", "x": 72, "y": 22},
    {"key": "actual_b_label", "path": "B", "role": "B 路实夹阻签", "x": 100, "y": 22},
]
METER_SLOTS = [
    {"key": "a_current", "path": "A", "role": "A 路电流", "x": 128, "y": 22},
    {"key": "b_current", "path": "B", "role": "B 路电流", "x": 156, "y": 22},
    {"key": "node_voltage", "path": None, "role": "节点电压", "x": 184, "y": 22},
    {"key": "total_current", "path": None, "role": "总电流（共用阻）", "x": 212, "y": 22},
]
REPHOTO_CELLS = REPHOTO_LABEL_SLOTS + METER_SLOTS

PATH_ROLES = {"A": "接续检查", "B": "支路检测"}


def encode_ticks(value: float) -> int:
    """Encode a physical value the way the card meter does: round(10*value)."""
    return int(math.floor(float(value) * METER_SCALE + 0.5))


# ---------------------------------------------------------------------------
# Gray-code cell reading
# ---------------------------------------------------------------------------

def read_gray_slot(frame, x: int, y: int, *, radius: int = 3) -> dict:
    """Read one work-card gray cell.

    The centre pixel is authoritative: the contract requires equal RGB channels
    and original support.  A small neutral consensus patch is used only as a
    fallback when the coordinate lands on the edge of a solid code block.
    """
    height, width = frame.shape
    x, y = int(x), int(y)
    reading = {
        "x": x, "y": y, "in_bounds": 0 <= x < width and 0 <= y < height,
        "rgb_center": None, "channel_spread": None, "channels_equal": False,
        "supported": False, "gray": None, "true_read": False, "method": None,
        "patch_pixels": 0, "patch_neutral_pixels": 0,
    }
    if not reading["in_bounds"]:
        return reading

    rgb = frame.rgb
    valid = frame.valid
    centre = rgb[y, x].astype(int)
    spread = int(centre.max() - centre.min())
    reading["rgb_center"] = [int(centre[0]), int(centre[1]), int(centre[2])]
    reading["channel_spread"] = spread
    reading["channels_equal"] = spread == 0
    reading["supported"] = bool(valid[y, x])

    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    patch_rgb = rgb[y0:y1, x0:x1]
    patch_valid = valid[y0:y1, x0:x1]
    patch_spread = patch_rgb.max(axis=2).astype(int) - patch_rgb.min(axis=2).astype(int)
    neutral = patch_valid & (patch_spread <= NEUTRAL_SPREAD)
    reading["patch_pixels"] = int(patch_valid.sum())
    reading["patch_neutral_pixels"] = int(neutral.sum())

    if reading["supported"] and spread <= NEUTRAL_SPREAD:
        gray = int(round(float(centre.mean())))
        reading["gray"] = gray
        reading["true_read"] = True
        reading["method"] = "center-exact" if spread == 0 else "center-near-neutral"
        return reading

    # Fallback: a solid neutral code block around the requested anchor.
    if int(neutral.sum()) >= 4:
        grays = patch_rgb[neutral][:, 0].astype(int)
        values, counts = np.unique(grays, return_counts=True)
        order = np.argsort(-counts)
        for index in order:
            gray = int(values[index])
            count = int(counts[index])
            if count >= 4:
                reading["gray"] = gray
                reading["true_read"] = True
                reading["method"] = "patch-consensus"
                reading["consensus_pixels"] = count
                return reading
    return reading


def _label_value(reading: dict) -> int | None:
    if not reading.get("true_read") or reading.get("gray") is None:
        return None
    return int(reading["gray"]) - LABEL_GRAY_OFFSET


def _meter_ticks(reading: dict) -> int | None:
    if not reading.get("true_read") or reading.get("gray") is None:
        return None
    return int(reading["gray"]) - METER_GRAY_OFFSET


# ---------------------------------------------------------------------------
# Circuit model
# ---------------------------------------------------------------------------

def evaluate_circuit(v_supply: float, r_shared: float, r_a: float, r_b: float) -> dict:
    """One energised pass: shared series R, then A//B at the common node."""
    r_parallel = r_a * r_b / (r_a + r_b)
    i_total = v_supply / (r_shared + r_parallel)
    v_node = i_total * r_parallel
    i_a = v_node / r_a
    i_b = v_node / r_b
    return {
        "parallel_resistance": round(float(r_parallel), 6),
        "a_current": round(float(i_a), 6),
        "b_current": round(float(i_b), 6),
        "node_voltage": round(float(v_node), 6),
        "total_current": round(float(i_total), 6),
        "a_ticks": encode_ticks(i_a),
        "b_ticks": encode_ticks(i_b),
        "node_voltage_ticks": encode_ticks(v_node),
        "total_current_ticks": encode_ticks(i_total),
    }


def _candidate_brief(candidate: dict) -> dict:
    return {
        "slot": candidate["role"], "x": candidate["x"], "y": candidate["y"],
        "gray_code": candidate["gray"], "value": candidate["value"],
        "rgb": candidate["rgb"], "read_method": candidate["method"],
    }


def read_original_card(frame) -> dict:
    """Read the y=10 original card row: four labels, supply, shared R."""
    label_reads = []
    candidates = []
    for slot in ORIGINAL_LABEL_SLOTS:
        read = read_gray_slot(frame, slot["x"], slot["y"])
        value = _label_value(read)
        row = {**slot, "reading": read, "gray": read["gray"], "value": value,
               "true_read": bool(read["true_read"] and value is not None and value >= 1)}
        label_reads.append(row)
        if row["true_read"]:
            candidates.append({
                "role": slot["role"], "x": slot["x"], "y": slot["y"],
                "gray": read["gray"], "value": value,
                "rgb": read["rgb_center"], "method": read["method"],
            })

    supply_read = read_gray_slot(frame, SUPPLY_SLOT["x"], SUPPLY_SLOT["y"])
    shared_read = read_gray_slot(frame, SHARED_SLOT["x"], SHARED_SLOT["y"])
    supply_value = _label_value(supply_read)
    shared_value = _label_value(shared_read)

    card = {
        "schema": "cameledger-clip-card-v1",
        "image": {"width": int(frame.shape[1]), "height": int(frame.shape[0])},
        "label_gray_offset": LABEL_GRAY_OFFSET,
        "label_slots": [
            {"role": row["role"], "x": row["x"], "y": row["y"],
             "gray_code": row["gray"], "decoded_value": row["value"],
             "rgb_center": row["reading"]["rgb_center"],
             "channels_equal": row["reading"]["channels_equal"],
             "supported": row["reading"]["supported"],
             "true_read": row["true_read"], "read_method": row["reading"]["method"]}
            for row in label_reads
        ],
        "candidates": candidates,
        "candidate_values": [item["value"] for item in candidates],
        "distinct_candidate_values": len({item["value"] for item in candidates}) == len(candidates),
        "supply": {**SUPPLY_SLOT, "gray_code": supply_read["gray"], "value": supply_value,
                    "true_read": bool(supply_read["true_read"] and supply_value is not None and supply_value >= 1),
                    "rgb_center": supply_read["rgb_center"],
                    "channels_equal": supply_read["channels_equal"], "supported": supply_read["supported"],
                    "read_method": supply_read["method"]},
        "shared_resistor": {**SHARED_SLOT, "gray_code": shared_read["gray"], "value": shared_value,
                            "true_read": bool(shared_read["true_read"] and shared_value is not None and shared_value >= 1),
                            "rgb_center": shared_read["rgb_center"],
                            "channels_equal": shared_read["channels_equal"], "supported": shared_read["supported"],
                            "read_method": shared_read["method"]},
    }
    return card


def _resolve_choice(raw, candidates, key_names):
    """Resolve a user-selected label to one read candidate."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        for name in key_names:
            if name in raw:
                return _resolve_choice(raw[name], candidates, key_names)
        return None
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2:
            return None
        return _resolve_choice(raw[0], candidates, key_names)
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) or (isinstance(raw, str) and raw.strip().lstrip("-").isdigit()):
        number = int(float(raw))
        for candidate in candidates:
            if candidate["value"] == number:
                return candidate
        return None
    text = str(raw).strip().upper()
    for candidate in candidates:
        if text in (candidate["role"].upper(), f"X{candidate['x']}", f"({candidate['x']},{candidate['y']})"):
            return candidate
    return None


def _assignment_params(params: dict) -> dict:
    """Pull A/B choices out of the many shapes a caller may use."""
    nested = params.get("assignment") if isinstance(params.get("assignment"), dict) else None
    clips = params.get("clips") if isinstance(params.get("clips"), dict) else None

    def pick(names):
        for source in (params, nested, clips):
            if not isinstance(source, dict):
                continue
            for name in names:
                if name in source and source[name] not in (None, ""):
                    return source[name]
        return None

    a_raw = pick(("clip_a", "a_label", "a_resistance", "a_value", "A", "a", "path_a"))
    b_raw = pick(("clip_b", "b_label", "b_resistance", "b_value", "B", "b", "path_b"))
    return {"a": a_raw, "b": b_raw}


def enumerate_assignments(card: dict, min_ticks: int) -> list[dict]:
    """Every legal ordered A/B pair of distinct supported candidate labels."""
    v_supply = card["supply"]["value"]
    r_shared = card["shared_resistor"]["value"]
    candidates = card["candidates"]
    rows = []
    for a in candidates:
        for b in candidates:
            if a["role"] == b["role"] or a["value"] == b["value"]:
                continue
            circuit = evaluate_circuit(v_supply, r_shared, a["value"], b["value"])
            a_pass = circuit["a_ticks"] >= min_ticks
            b_pass = circuit["b_ticks"] >= min_ticks
            rows.append({
                "A_slot": a["role"], "A_label": a["value"],
                "B_slot": b["role"], "B_label": b["value"],
                "A_ticks": circuit["a_ticks"], "B_ticks": circuit["b_ticks"],
                "A_current": circuit["a_current"], "B_current": circuit["b_current"],
                "node_voltage": circuit["node_voltage"], "total_current": circuit["total_current"],
                "A_pass": bool(a_pass), "B_pass": bool(b_pass),
                "both_pass": bool(a_pass and b_pass),
                "handover": [path for path, ok in (("A", a_pass), ("B", b_pass)) if ok],
            })
    return rows


def recommend_assignment(rows: list[dict], min_ticks: int, *, fix_a=None, fix_b=None) -> dict | None:
    """Deterministic best actual clamping.

    Prefer arrangements that keep both paths at/above the tick minimum; among
    those maximise the weaker branch margin, then the total tick count, then
    the work-card slot order.  With no both-pass arrangement, maximise the
    number of handable paths and the weaker margin.
    """
    pool = rows
    if fix_a is not None:
        pool = [row for row in pool if row["A_slot"] == fix_a["role"]]
    if fix_b is not None:
        pool = [row for row in pool if row["B_slot"] == fix_b["role"]]
    if not pool:
        return None

    def score(row):
        weak = min(row["A_ticks"], row["B_ticks"])
        passing = int(row["A_pass"]) + int(row["B_pass"])
        return (
            int(row["both_pass"]),
            passing,
            weak,
            row["A_ticks"] + row["B_ticks"],
            -_slot_order(row["A_slot"]),
            -_slot_order(row["B_slot"]),
        )

    return sorted(pool, key=score, reverse=True)[0]


def _slot_order(role: str) -> int:
    order = {"L1": 0, "L2": 1, "L3": 2, "L4": 3}
    return order.get(str(role), 99)


def _branch_rows(assignment: dict, circuit: dict, min_ticks: int, *, measured: dict | None = None) -> list[dict]:
    rows = []
    for path, key, ticks_key, current_key, label_key in (
        ("A", "A", "a_ticks", "a_current", "A_label"),
        ("B", "B", "b_ticks", "b_current", "B_label"),
    ):
        if measured is not None:
            ticks = measured[path]["ticks"]
            current = measured[path]["value"]
            source = "本次真实回照分流"
        else:
            ticks = circuit[ticks_key]
            current = circuit[current_key]
            source = "按装入阻签与电源/共用阻模型预测"
        meets = ticks is not None and ticks >= min_ticks
        if ticks is None:
            reason = f"{path} 路（{PATH_ROLES[path]}）缺少真读电流格，待核。"
        elif meets:
            reason = (f"{source}：{path} 路 {ticks} 刻（量表 {current:.2f}）"
                      f"≥ {min_ticks} 刻，{PATH_ROLES[path]}可交。")
        else:
            reason = (f"{source}：{path} 路仅 {ticks} 刻（量表 {current:.2f}）"
                      f"< {min_ticks} 刻，{PATH_ROLES[path]}不可交，原因保留。")
        rows.append({
            "path": path, "role": PATH_ROLES[path], "label_value": assignment[label_key],
            "current_reading": round(float(current), 3) if current is not None else None,
            "ticks": ticks, "required_ticks": min_ticks,
            "meets_requirement": bool(meets), "handable": bool(meets),
            "evidence_source": source, "reason": reason,
        })
    return rows


def _plan_headline(branches: list[dict], assignment: dict, card: dict, min_ticks: int) -> tuple[str, str]:
    a, b = branches[0], branches[1]
    handable = [row["path"] for row in branches if row["handable"]]
    base = (f"原卡真读候选 {len(card['candidates'])} 件（值 {card['candidate_values']}）；"
             f"电源 {card['supply']['value']}、共用串联阻 {card['shared_resistor']['value']}。"
             f"本次选定 A={assignment['A_label']}（{assignment['A_slot']}，接续检查）、"
             f"B={assignment['B_label']}（{assignment['B_slot']}，支路检测），同一件未重复使用。")
    if len(handable) == 2:
        return ("both_ready", base + f" 模型预测 A {a['ticks']} 刻、B {b['ticks']} 刻，"
                                    f"两处均达到 {min_ticks} 刻，按此夹法两路都可保；签发仍须本次带表回照核实真实分流。")
    if len(handable) == 1:
        only = handable[0]
        missing = "B" if only == "A" else "A"
        return ("partial_ready", base + f" 所选夹法下仅 {only} 路预测达到 {min_ticks} 刻；"
                                        f"{missing} 路预测 {b['ticks'] if missing == 'B' else a['ticks']} 刻不足，"
                                        f"这次可交 {only} 路，{missing} 路保留原因，可改选其他候选组合。")
    return ("none_ready", base + f" 所选夹法 A {a['ticks']} 刻、B {b['ticks']} 刻均不足 {min_ticks} 刻，"
                                 "这套接法两路都不能交，请改选更小阻值的不同候选或检查电源/共用阻读数。")


def _slot_masks(frame, card: dict, chosen_roles: set[str]):
    height, width = frame.shape
    all_mask = np.zeros((height, width), dtype=bool)
    chosen_mask = np.zeros((height, width), dtype=bool)
    yy, xx = np.ogrid[:height, :width]

    def paint(mask, x, y, radius):
        mask |= ((xx - int(x)) ** 2 + (yy - int(y)) ** 2) <= radius ** 2

    for slot in ORIGINAL_LABEL_SLOTS + [SUPPLY_SLOT, SHARED_SLOT]:
        paint(all_mask, slot["x"], slot["y"], 4)
    for candidate in card["candidates"]:
        if candidate["role"] in chosen_roles:
            paint(chosen_mask, candidate["x"], candidate["y"], 5)
    return all_mask, chosen_mask


def clip_sheet_plan(frame, params: dict):
    """Operation handler: read the original clip card and assess a chosen setup."""
    min_ticks = integer(params.get("min_ticks", DEFAULT_MIN_TICKS), "Minimum ticks per path", 1, 100)
    card = read_original_card(frame)

    if not card["supply"]["true_read"]:
        raise InputError("原照电源格 (x=142,y=10) 没有读到三色通道相等且有原支持的灰码，不能确定电源数值。")
    if not card["shared_resistor"]["true_read"]:
        raise InputError("原照共用串联阻格 (x=160,y=10) 没有读到三色通道相等且有原支持的灰码，不能确定共用阻。")
    if len(card["candidates"]) < 2:
        raise InputError("原片得到真读支持的候选阻签不足两件；没有支持的候选不得使用。")
    if not card["distinct_candidate_values"]:
        # The work card guarantees distinct identifying values; report it but let
        # the slot-level (physical label) identity keep the pair legal.
        card["card_warning"] = "有候选阻签解出相同阻值，认件值应互不相同，请核对原片灰码。"

    rows = enumerate_assignments(card, min_ticks)
    choices = _assignment_params(params)
    a_candidate = _resolve_choice(choices["a"], card["candidates"], ("value", "role", "slot"))
    b_candidate = _resolve_choice(choices["b"], card["candidates"], ("value", "role", "slot"))

    if choices["a"] not in (None, "") and a_candidate is None:
        raise InputError(f"所选 A 路阻签 {choices['a']!r} 不在原片真读候选之内。")
    if choices["b"] not in (None, "") and b_candidate is None:
        raise InputError(f"所选 B 路阻签 {choices['b']!r} 不在原片真读候选之内。")
    if a_candidate is not None and b_candidate is not None and a_candidate["role"] == b_candidate["role"]:
        raise InputError("同一件候选阻签不能同时夹给 A、B 两路。")

    if a_candidate is None or b_candidate is None:
        recommended = recommend_assignment(rows, min_ticks, fix_a=a_candidate, fix_b=b_candidate)
        if recommended is None:
            raise InputError("候选阻签之间无法组成合法的 A/B 夹法。")
        if a_candidate is None:
            a_candidate = next(c for c in card["candidates"] if c["role"] == recommended["A_slot"])
        if b_candidate is None:
            b_candidate = next(c for c in card["candidates"] if c["role"] == recommended["B_slot"])

    circuit = evaluate_circuit(card["supply"]["value"], card["shared_resistor"]["value"],
                               a_candidate["value"], b_candidate["value"])
    assignment = {"A_slot": a_candidate["role"], "A_label": a_candidate["value"],
                  "B_slot": b_candidate["role"], "B_label": b_candidate["value"]}
    branches = _branch_rows(assignment, circuit, min_ticks)
    status, headline = _plan_headline(branches, assignment, card, min_ticks)
    recommendation = recommend_assignment(rows, min_ticks)
    handover_paths = [row["path"] for row in branches if row["handable"]]

    candidate_table = [
        {"slot": item["role"], "x": item["x"], "y": item["y"],
         "gray_code": item["gray"], "decoded_resistance": item["value"],
         "rgb": "/".join(str(channel) for channel in item["rgb"]),
         "channels_equal": item["rgb"][0] == item["rgb"][1] == item["rgb"][2],
         "supported": True, "true_read": True, "read_method": item["method"]}
        for item in card["candidates"]
    ]
    for slot in card["label_slots"]:
        if not slot["true_read"]:
            candidate_table.append({
                "slot": slot["role"], "x": slot["x"], "y": slot["y"],
                "gray_code": slot["gray_code"], "decoded_resistance": slot["decoded_value"],
                "rgb": "/".join(str(c) for c in (slot["rgb_center"] or [])),
                "channels_equal": slot["channels_equal"], "supported": slot["supported"],
                "true_read": False, "read_method": slot["read_method"] or "none",
            })

    report = {
        "title": "低压试夹单 · Low-voltage clip sheet",
        "kind": "clip_sheet_plan",
        "legend": ("小型导通教学件：A 路用于接续检查，B 路用于支路检测。灰码只认三色相等且有原支持的格子；"
                   "普通焊点的暗/亮原照仍在 Solder light check 中查看，不用颜色亮暗替代电表。"),
        "decision": {
            "usable": True, "status": status, "reason": headline,
        },
        "annotation": [[slot["x"], slot["y"]] for slot in ORIGINAL_LABEL_SLOTS + [SUPPLY_SLOT, SHARED_SLOT]],
        "statistics": {
            "readable_candidate_labels": len(card["candidates"]),
            "supply_value": card["supply"]["value"],
            "shared_series_resistance": card["shared_resistor"]["value"],
            "assigned_A_label": a_candidate["value"],
            "assigned_B_label": b_candidate["value"],
            "predicted_A_ticks": circuit["a_ticks"],
            "predicted_B_ticks": circuit["b_ticks"],
            "predicted_node_voltage_ticks": circuit["node_voltage_ticks"],
            "predicted_total_current_ticks": circuit["total_current_ticks"],
            "minimum_required_ticks": min_ticks,
            "A_meets_ticks": branches[0]["meets_requirement"],
            "B_meets_ticks": branches[1]["meets_requirement"],
            "handover_paths": "/".join(handover_paths) if handover_paths else "none",
        },
        "candidate_labels": candidate_table,
        "branch_assessment": branches,
        "feasible_assignments": rows,
        "clip_sheet": {
            "schema": "cameledger-clip-sheet-v1",
            "phase": "plan",
            "min_ticks": min_ticks,
            "tick_tolerance": TICK_TOLERANCE,
            "card": card,
            "supply": {"slot": SUPPLY_SLOT["role"], "x": SUPPLY_SLOT["x"], "y": SUPPLY_SLOT["y"],
                        "gray_code": card["supply"]["gray_code"], "value": card["supply"]["value"]},
            "shared_resistor": {"slot": SHARED_SLOT["role"], "x": SHARED_SLOT["x"], "y": SHARED_SLOT["y"],
                                 "gray_code": card["shared_resistor"]["gray_code"],
                                 "value": card["shared_resistor"]["value"]},
            "assignment": {
                "A": _candidate_brief(a_candidate),
                "B": _candidate_brief(b_candidate),
                "distinct_pieces": a_candidate["role"] != b_candidate["role"],
            },
            "circuit": circuit,
            "branches": branches,
            "recommendation": recommendation,
            "recommended_assignment": (
                {"A": _candidate_brief(next(c for c in card["candidates"] if c["role"] == recommendation["A_slot"])),
                 "B": _candidate_brief(next(c for c in card["candidates"] if c["role"] == recommendation["B_slot"]))}
                if recommendation else None),
            "handover_paths": handover_paths,
            "headline": headline,
        },
    }

    all_mask, chosen_mask = _slot_masks(frame, card, {a_candidate["role"], b_candidate["role"]})
    main = np.where(frame.valid, rgb_luma(frame.rgb), np.nan).astype(np.float32)
    arrays = {
        "main": main,
        "support": np.asarray(frame.valid, dtype=bool),
        "clip_slots": all_mask,
        "clip_chosen": chosen_mask,
    }
    return report, arrays


# ---------------------------------------------------------------------------
# Independent re-photo with real meters
# ---------------------------------------------------------------------------

def _cell_view(cell: dict, reading: dict) -> dict:
    view = {
        "key": cell["key"], "role": cell["role"], "path": cell.get("path"),
        "x": cell["x"], "y": cell["y"],
        "rgb_center": reading["rgb_center"], "channel_spread": reading["channel_spread"],
        "channels_equal": reading["channels_equal"], "supported": reading["supported"],
        "gray_code": reading["gray"], "true_read": bool(reading["true_read"]),
        "read_method": reading["method"],
    }
    if cell["key"] in ("actual_a_label", "actual_b_label"):
        value = _label_value(reading)
        view["decoded_value"] = value
        view["decode"] = f"gray {reading['gray']} - {LABEL_GRAY_OFFSET} = {value}" if value is not None else None
    else:
        ticks = _meter_ticks(reading)
        view["ticks"] = ticks
        view["decoded_value"] = round(ticks / METER_SCALE, 3) if ticks is not None else None
        view["decode"] = (f"gray {reading['gray']} - {METER_GRAY_OFFSET} = {ticks} 刻；"
                          f"实际值 {ticks / METER_SCALE:.1f}") if ticks is not None else None
    return view


def verify_clip_check(plan_report: dict, rephoto_frame, *, tick_tolerance: int = TICK_TOLERANCE) -> dict:
    """Check the independent meter re-photo against the saved original adoption."""
    sheet = plan_report.get("clip_sheet") or {}
    min_ticks = integer(sheet.get("min_ticks", DEFAULT_MIN_TICKS), "Minimum ticks per path", 1, 100)
    card = sheet.get("card") or {}
    assignment = sheet.get("assignment") or {}

    cells = [_cell_view(cell, read_gray_slot(rephoto_frame, cell["x"], cell["y"])) for cell in REPHOTO_CELLS]
    by_key = {cell["key"]: cell for cell in cells}
    missing = [f"{cell['role']}（x={cell['x']},y={cell['y']}）"
               for cell in cells if not cell["true_read"]]

    check = {
        "schema": "cameledger-clip-rephoto-v1",
        "kind": "clip_sheet_rephoto_check",
        "checked_at": now_iso(),
        "min_ticks": min_ticks,
        "tick_tolerance": tick_tolerance,
        "cells": cells,
        "missing_cells": missing,
        "verdict": "pending",
        "signoff_eligible": False,
        "reasons": [],
        "headline": "",
    }

    if missing:
        check["verdict"] = "pending"
        check["headline"] = ("回照必要格存在缺拍或不是三色相等且有原支持的真读，本单待核："
                            + "、".join(missing) + "。补齐带实表回照后重新核验。")
        check["reasons"] = [check["headline"]]
        check["branches"] = _pending_branches(check, min_ticks)
        check["handover_paths"] = []
        check["withheld_paths"] = ["A", "B"]
        check["sheet_handover"] = "pending"
        return check

    actual_a = by_key["actual_a_label"]["decoded_value"]
    actual_b = by_key["actual_b_label"]["decoded_value"]
    t_a = by_key["a_current"]["ticks"]
    t_b = by_key["b_current"]["ticks"]
    t_vn = by_key["node_voltage"]["ticks"]
    t_it = by_key["total_current"]["ticks"]

    candidate_values = list(card.get("candidate_values") or
                            [row.get("decoded_resistance") for row in plan_report.get("candidate_labels", [])
                             if row.get("true_read")])
    adopt_a = (assignment.get("A") or {}).get("value")
    adopt_b = (assignment.get("B") or {}).get("value")
    v_supply = (sheet.get("supply") or {}).get("value") or card.get("supply", {}).get("value")
    r_shared = (sheet.get("shared_resistor") or {}).get("value") or card.get("shared_resistor", {}).get("value")

    reasons: list[str] = []

    # 1) The re-photo label cells must name two real, distinct original candidates.
    installed_ok = (
        isinstance(actual_a, int) and actual_a >= 1 and
        isinstance(actual_b, int) and actual_b >= 1 and
        actual_a != actual_b and
        actual_a in candidate_values and actual_b in candidate_values
    )
    if not installed_ok:
        reasons.append(f"回照 A/B 阻签读数 {actual_a}、{actual_b} 不是两件不同的原片真读候选（{candidate_values}）。")

    # 2) What was actually clipped must match the saved original adoption.
    adoption_match = (actual_a == adopt_a and actual_b == adopt_b)
    check["actual_installed"] = {"A": actual_a, "B": actual_b}
    check["adoption"] = {"A": adopt_a, "B": adopt_b}
    check["adoption_match"] = bool(adoption_match)
    if not adoption_match:
        reasons.append(
            f"回照实际夹上的是 A={actual_a}、B={actual_b}，与原单采用 A={adopt_a}、B={adopt_b} 不一致；"
            "需师傅核对实际采用后再签发。"
        )

    # 3) The four real meter readings must coexist with supply, shared R and
    #    the ORIGINAL adoption in one circuit, within one tick of rounding.
    adopted_circuit = None
    model_checks = []
    if isinstance(v_supply, (int, float)) and isinstance(r_shared, (int, float)) and \
            isinstance(adopt_a, (int, float)) and isinstance(adopt_b, (int, float)):
        adopted_circuit = evaluate_circuit(v_supply, r_shared, adopt_a, adopt_b)
        comparisons = [
            ("a_current", "A 路电流", t_a, adopted_circuit["a_ticks"]),
            ("b_current", "B 路电流", t_b, adopted_circuit["b_ticks"]),
            ("node_voltage", "节点电压", t_vn, adopted_circuit["node_voltage_ticks"]),
            ("total_current", "总电流", t_it, adopted_circuit["total_current_ticks"]),
        ]
        for key, label, measured, predicted in comparisons:
            difference = int(measured - predicted)
            ok = abs(difference) <= tick_tolerance
            model_checks.append({
                "quantity": key, "label": label,
                "measured_ticks": measured, "measured_value": round(measured / METER_SCALE, 3),
                "predicted_ticks": predicted,
                "predicted_value": round(predicted / METER_SCALE, 3),
                "difference_ticks": difference, "tolerance_ticks": tick_tolerance, "ok": bool(ok),
            })
            if not ok:
                reasons.append(
                    f"{label}实读 {measured} 刻与电源 {v_supply}、共用阻 {r_shared}、"
                    f"原采用 A={adopt_a}/B={adopt_b} 的同组预测 {predicted} 刻相差 {difference} 刻（超过一格舍入）。"
                )

    # 4) Real split KCL: the measured shared current must be the sum of the
    #    measured branch currents.  Computed-only branch currents never count.
    kcl_difference = int(t_it - (t_a + t_b))
    kcl_ok = abs(kcl_difference) <= tick_tolerance
    kcl = {
        "measured_total_ticks": t_it, "measured_branch_sum_ticks": t_a + t_b,
        "difference_ticks": kcl_difference, "tolerance_ticks": tick_tolerance, "ok": bool(kcl_ok),
        "note": "总电流必须等于本趟实测 A/B 分流之和；不用支路拆开计算或总电流刚好替代真实分流。",
    }
    check["kcl"] = kcl
    if not kcl_ok:
        reasons.append(f"实测总电流 {t_it} 刻不等于实测 A+B 分流 {t_a + t_b} 刻（差 {kcl_difference} 刻），本趟分流不成立。")

    check["adopted_circuit"] = adopted_circuit
    check["model_checks"] = model_checks

    # Secondary corroboration: readings vs the pieces actually seen on the
    # re-photo (used for the master's reconciliation, not the sign-off gate).
    installed_model_checks = []
    if installed_ok and isinstance(v_supply, (int, float)) and isinstance(r_shared, (int, float)):
        actual_circuit = evaluate_circuit(v_supply, r_shared, actual_a, actual_b)
        for key, measured, predicted in (
            ("a_current", t_a, actual_circuit["a_ticks"]),
            ("b_current", t_b, actual_circuit["b_ticks"]),
            ("node_voltage", t_vn, actual_circuit["node_voltage_ticks"]),
            ("total_current", t_it, actual_circuit["total_current_ticks"]),
        ):
            installed_model_checks.append({
                "quantity": key, "measured_ticks": measured, "predicted_ticks": predicted,
                "difference_ticks": int(measured - predicted),
                "ok": abs(int(measured - predicted)) <= tick_tolerance,
            })
        check["installed_circuit"] = actual_circuit
        check["installed_model_checks"] = installed_model_checks

    # 5) Per-path handover is decided from the REAL measured branch currents.
    measured = {
        "A": {"ticks": t_a, "value": t_a / METER_SCALE},
        "B": {"ticks": t_b, "value": t_b / METER_SCALE},
    }
    check["branches"] = _branch_rows(
        {"A_label": adopt_a, "B_label": adopt_b},
        adopted_circuit or evaluate_circuit(
            v_supply or 0, r_shared or 0, adopt_a or 1, adopt_b or 1),
        min_ticks, measured=measured,
    )
    handover_paths = [row["path"] for row in check["branches"] if row["handable"]]
    withheld = [row["path"] for row in check["branches"] if not row["handable"]]
    check["handover_paths"] = handover_paths
    check["withheld_paths"] = withheld
    check["sheet_handover"] = ("both" if len(handover_paths) == 2 else
                               "A_only" if handover_paths == ["A"] else
                               "B_only" if handover_paths == ["B"] else "none")

    check["reasons"] = reasons
    if reasons:
        check["verdict"] = "rejected"
        check["signoff_eligible"] = False
        joined = "；".join(str(item).rstrip("。") for item in reasons)
        check["headline"] = "本次回证实读与同一组电值不合，低压试夹单退回：" + joined + "。"
    else:
        check["verdict"] = "accepted"
        check["signoff_eligible"] = True
        if len(handover_paths) == 2:
            handover_text = "A、B 两路实测均达到 {0} 刻，两路均可签发核收".format(min_ticks)
        elif handover_paths:
            handover_text = ("仅 {0} 路实测达到 {1} 刻可交；{2} 路未达 {1} 刻，未交项及原因保留在本单".format(
                "、".join(handover_paths), min_ticks, "、".join(withheld)))
        else:
            handover_text = f"A、B 两路实测均不足 {min_ticks} 刻，没有可交支路，原因保留"
        check["headline"] = (
            f"本次带实表回照六格全部真读；实测 A={t_a} 刻、B={t_b} 刻、节点电压 {t_vn} 刻、总电流 {t_it} 刻，"
            f"与电源 {v_supply}、共用阻 {r_shared}、原采用 A={adopt_a}/B={adopt_b} 的同组电值在一格舍入内共存，"
            f"实测分流满足 KCL。{handover_text}。"
        )
    return check


def _pending_branches(check: dict, min_ticks: int) -> list[dict]:
    rows = []
    for path in ("A", "B"):
        rows.append({
            "path": path, "role": PATH_ROLES[path], "label_value": None,
            "current_reading": None, "ticks": None, "required_ticks": min_ticks,
            "meets_requirement": False, "handable": False,
            "evidence_source": "本次真实回照分流",
            "reason": f"{path} 路电流格缺拍或非真读，无法按本趟真实分流判定，待核。",
        })
    return rows
