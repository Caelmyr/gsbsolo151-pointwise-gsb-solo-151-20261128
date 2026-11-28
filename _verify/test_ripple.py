"""Standalone verification for rolled-texture spacing alignment and ridge recheck."""

import sys
import tempfile

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np

from cameledger.frame import Frame, Scene
from cameledger.operations import compute
from cameledger.store import WorkspaceStore
from cameledger.texture import rolled_texture_alignment


def make_ripple_frame(name, pitch=20.0, phase=3.0, amp=0.15, base=0.35,
                      shift=0, gap=False, seed=0):
    rng = np.random.default_rng(seed)
    height, width = 120, 220
    y, x = np.indices((height, width))
    # Triangle wave: linear slopes give an immediate-neighbour contrast of
    # 4*amp/pitch at every exact peak and trough.
    z = (x - phase) / pitch
    triangle = 1.0 - 4.0 * np.abs(z - np.round(z))
    noise = rng.normal(0, 0.003, (height, width))
    luma = np.clip(base + amp * triangle + noise + 0.01 * np.sin(y * 0.21), 0, 1)
    rgb = np.repeat((luma * 255).round().astype(np.uint8)[..., None], 3, axis=2)
    valid = np.ones((height, width), dtype=bool)
    if gap:
        valid[40:50, 95:104] = False
    scene = Scene.read({
        "name": name, "captured_at": "2026-11-20T10:00:00+00:00",
        "instrument": "synthetic", "orientation": "upright", "light_mode": "transmitted",
        "glass_style": "clear", "panel_face": "interior", "mm_per_pixel": 0.02,
        "notes": "synthetic ripple",
    }, synthetic=True)
    if shift:
        rgb = np.roll(rgb, shift, axis=1)
        valid = np.roll(valid, shift, axis=1)
    return Frame(rgb, valid, scene)


def frame_with_bright_left_shoulder(source, row, centre_col, half_width):
    """Repeat shot where the left shoulder of one centre is lifted to peak level."""
    rgb = source.rgb.copy()
    target = np.clip(rgb[row, centre_col].astype(int) + 8, 0, 255).astype(np.uint8)
    rgb[row, centre_col - half_width] = target
    return Frame(rgb, source.valid.copy(), source.metadata)


def rect(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def main():
    failures = []

    def check(cond, label):
        print(("PASS" if cond else "FAIL"), "-", label)
        if not cond:
            failures.append(label)

    # --- direct unit-level checks -------------------------------------------
    frame = make_ripple_frame("ripple A")
    params = {
        "points": rect(10, 20, 210, 100), "row_a": 30, "row_b": 70,
        "origin_column": 23, "near_pitch_pixels": 20.0, "far_pitch_pixels": 24.0,
        "minimum_contrast": 0.02, "preference": "coverage", "polarity": "bright_peak",
    }
    report, arrays = rolled_texture_alignment(frame, params)
    alignments = {item["pitch_pixels"]: item for item in report["pitch_alignments"]}
    near = alignments[20.0]
    far = alignments[24.0]
    check(near["confirmed_centres"] >= 6, f"true 20px pitch confirms many centres (got {near['confirmed_centres']})")
    check(report["statistics"]["adopted_pitch_pixels"] == 20.0, "coverage mode adopts the 20px grade")
    check(report["adopted"]["columns"] == near["columns"], "adopted grade stores centre columns")
    check(arrays["texture_centre"].sum() == 2 * near["confirmed_centres"], "texture_centre plane marks both rows")
    check(all(c["row_a_columns"] == c["row_b_columns"] for c in [near]), "same column list used on both rows")
    check(far["confirmed_centres"] < near["confirmed_centres"], "wrong 24px pitch confirms fewer centres")
    check(near["weakest_centre_contrast"] is not None and near["weakest_centre_contrast"] >= 0.02,
          "weakest centre still clears the contrast floor")
    check(report["adopted"]["rows"] == [30, 70], "both original rows are recorded")
    first, last = near["centres"][0], near["centres"][-1]
    check(first["measured_both_rows"] and last["measured_both_rows"],
          "first and last counted centres have measured neighbours on both rows")

    # display: actual two-row column positions are present per centre
    sample_centre = next(c for c in near["centres"] if c["confirmed_centre"])
    check(sample_centre["row_a"]["centre_luminance"] is not None
          and sample_centre["row_b"]["centre_luminance"] is not None,
          "each centre reports both rows' measured luminance and shoulders")

    # prominence mode: weakest contrast becomes the leading criterion
    params["preference"] = "prominence"
    report_p, _ = rolled_texture_alignment(frame, params)
    check(report_p["statistics"]["preference"] == "prominence", "preference switches to prominence")
    check(report_p["statistics"]["adopted_pitch_pixels"] == 20.0,
          "prominence mode still picks the grade whose weakest centre is strongest")

    # dark valley polarity: a brighter base keeps valleys measurable after
    # display gamma; valleys sit half a pitch away from the peaks
    valley_frame = make_ripple_frame("ripple bright", base=0.6, amp=0.15)
    params_valley = dict(params, polarity="dark_valley", preference="coverage",
                         origin_column=33, minimum_contrast=0.015)
    report_v, arrays_v = rolled_texture_alignment(valley_frame, params_valley)
    check(report_v["statistics"]["adopted_pitch_pixels"] == 20.0,
          "dark-valley polarity also recovers the 20px pitch")
    check(arrays_v["texture_centre"].sum() > 0, "valley centres marked on plane")

    # support gap: centres lacking an original on either row must not count
    gapped = make_ripple_frame("ripple gap", gap=True)
    report_g, _ = rolled_texture_alignment(gapped, dict(params, row_b=45))
    near_g = next(item for item in report_g["pitch_alignments"] if item["pitch_pixels"] == 20.0)
    tainted = [c for c in near_g["centres"]
               if any(abs(c["column"] - gap_col) <= 1 for gap_col in range(95, 104))]
    check(tainted and all(not c["confirmed_centre"] for c in tainted),
          "centres touching the support gap are rejected but still listed")

    # strict threshold rejection
    strict = dict(params, minimum_contrast=0.5, preference="coverage")
    report_s, arrays_s = rolled_texture_alignment(gapped, strict)
    check(report_s["statistics"]["usable_alignment"] is False,
          "impossible contrast floor leaves no adopted grade")
    check(report_s["adopted"] is None and arrays_s["texture_centre"].sum() == 0,
          "no adoption and empty centre plane when fewer than three centres qualify")

    # validation errors
    def expect_error(label, **overrides):
        bad = dict(params)
        bad.pop("preference", None)
        bad.update(overrides)
        try:
            rolled_texture_alignment(frame, bad)
        except Exception as exc:  # noqa: BLE001
            check(True, f"error raised: {label} ({exc})")
            return
        check(False, f"error expected: {label}")

    expect_error("row outside rectangle", row_a=5)
    expect_error("identical rows", row_b=30)
    expect_error("origin outside rectangle", origin_column=215)
    expect_error("equal pitches", far_pitch_pixels=20.0)
    expect_error("bad preference", preference="loud")
    expect_error("bad polarity", polarity="sideways")

    # --- end-to-end through the operation store/dispatch --------------------
    with tempfile.TemporaryDirectory() as tmp:
        store = WorkspaceStore(tmp)
        ws = store.create_workspace("Ripple verification", "bench")
        handles = [store.add_capture(ws["id"], make_ripple_frame(f"frame {i}", seed=i)) for i in range(2)]
        cap_ids = [h.id for h in handles]

        # spacing alignment via compute(), saved as the adopted grade
        _, opts, report_c, arrays_c = compute(
            store, ws["id"], "spacing-align", cap_ids[:1],
            {"points": rect(10, 20, 210, 100), "row_a": 30, "row_b": 70, "origin_column": 23,
             "near_pitch_pixels": 20.0, "far_pitch_pixels": 24.0,
             "minimum_contrast": 0.02, "preference": "coverage"},
        )
        check(report_c["statistics"]["adopted_pitch_pixels"] == 20.0, "compute() dispatches spacing-align")
        saved = store.create_result(ws["id"], "spacing-align", handles[:1], opts, report_c, arrays_c)
        check(saved.report["adopted"]["pitch_pixels"] == 20.0, "adopted grade persists on the finding")
        adopted_col = saved.report["adopted"]["columns"][2]

        # ridge recheck on the repeat shot of the same cell and light position
        _, _, ridge_report, ridge_arrays = compute(
            store, ws["id"], "texture-ridge", cap_ids[1:],
            {"points": rect(10, 20, 210, 100), "radius": 2.4, "rough_limit": 0.001,
             "spacing_result_id": saved.id, "ridge_row": 45,
             "ridge_centre_column": adopted_col, "ridge_half_width": 3, "ridge_contrast": 0.02},
        )
        rc = ridge_report["ridge_check"]
        check(rc["all_positions_measured"] is True, "three ridge positions all have originals")
        check(rc["status"] == "confirmed_bright_ridge",
              f"bright ridge confirmed when centre beats both shoulders ({rc['status']})")
        check(ridge_arrays["bright_ridge"].sum() == 1, "one confirmed bright ridge marked")
        check(ridge_arrays["texture_centre"].sum() == 1, "checked centre column marked")
        check("texture_median" in ridge_report["statistics"], "original roughness statistics retained")

        # only-one-shoulder case: the repeat shot lifts one shoulder to peak level
        shoulder_frame = frame_with_bright_left_shoulder(
            store.load_frame(handles[1]), 45, adopted_col, 3)
        shoulder_handle = store.add_capture(ws["id"], shoulder_frame)
        _, _, one_shoulder, _ = compute(
            store, ws["id"], "texture-ridge", [shoulder_handle.id],
            {"points": rect(10, 20, 210, 100), "radius": 2.4, "rough_limit": 0.001,
             "spacing_result_id": saved.id, "ridge_row": 45,
             "ridge_centre_column": adopted_col, "ridge_half_width": 3, "ridge_contrast": 0.02},
        )
        check(one_shoulder["ridge_check"]["status"] == "unconfirmed_single_or_no_shoulder",
              "beating only one shoulder stays unconfirmed")
        check(one_shoulder["ridge_check"]["brighter_than_both_shoulders"] is False,
              "report explicitly records the failed both-shoulder condition")

        # missing original at one of the three positions
        gap_handle = store.add_capture(ws["id"], make_ripple_frame("gapped repeat", gap=True))
        gap_near = next(item for item in report_c["pitch_alignments"] if item["pitch_pixels"] == 20.0)
        gap_col = next(c["column"] for c in gap_near["centres"]
                       if any(abs(c["column"] - g) <= 3 for g in range(95, 104)))
        _, _, missing, missing_arrays = compute(
            store, ws["id"], "texture-ridge", [gap_handle.id],
            {"points": rect(10, 20, 210, 100), "radius": 2.4, "rough_limit": 0.001,
             "spacing_result_id": saved.id, "ridge_row": 45,
             "ridge_centre_column": gap_col, "ridge_half_width": 3, "ridge_contrast": 0.02},
        )
        check(missing["ridge_check"]["status"] == "unconfirmed_missing_original",
              "a missing original at any position records unconfirmed")
        check(missing_arrays["bright_ridge"].sum() == 0, "no bright ridge marked without full support")

        # column not part of the saved adopted set
        try:
            compute(store, ws["id"], "texture-ridge", cap_ids[1:],
                    {"points": rect(10, 20, 210, 100), "spacing_result_id": saved.id,
                     "ridge_row": 45, "ridge_centre_column": adopted_col + 1,
                     "ridge_half_width": 3, "ridge_contrast": 0.02})
            check(False, "non-adopted column should be rejected")
        except Exception as exc:  # noqa: BLE001
            check(True, f"non-adopted column rejected ({exc})")

        # reference to another operation type is rejected
        rough_saved = store.create_result(
            ws["id"], "texture-ridge", handles[1:], {}, ridge_report, ridge_arrays)
        try:
            compute(store, ws["id"], "texture-ridge", cap_ids[1:],
                    {"points": rect(10, 20, 210, 100), "spacing_result_id": rough_saved.id,
                     "ridge_row": 45, "ridge_centre_column": adopted_col,
                     "ridge_half_width": 3, "ridge_contrast": 0.02})
            check(False, "non-spacing reference should be rejected")
        except Exception as exc:  # noqa: BLE001
            check(True, f"non-spacing reference rejected ({exc})")

        # without a referenced finding, roughness still runs unchanged
        _, _, plain, plain_arrays = compute(
            store, ws["id"], "texture-ridge", cap_ids[:1],
            {"points": rect(10, 20, 210, 100), "radius": 2.4, "rough_limit": 0.04})
        check("ridge_check" not in plain, "no ridge block without an adopted finding")
        check(plain_arrays["bright_ridge"].sum() == 0 and plain_arrays["texture_centre"].sum() == 0,
              "empty ridge planes without a reference")

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S)")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
