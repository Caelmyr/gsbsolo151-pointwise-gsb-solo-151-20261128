"""End-to-end HTTP verification through the Flask workbench API."""

import io
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/_verify")

import numpy as np
from PIL import Image

from cameledger.web import create_app
from test_ripple import frame_with_bright_left_shoulder, make_ripple_frame, rect


def png_upload(frame):
    photo = Image.fromarray(frame.rgb)
    support = Image.fromarray((frame.valid * 255).astype(np.uint8))
    photo_buf, support_buf = io.BytesIO(), io.BytesIO()
    photo.save(photo_buf, format="PNG")
    support.save(support_buf, format="PNG")
    photo_buf.seek(0)
    support_buf.seek(0)
    return photo_buf, support_buf


def main():
    failures = []

    def check(cond, label):
        print(("PASS" if cond else "FAIL"), "-", label)
        if not cond:
            failures.append(label)

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(tmp)
        client = app.test_client()

        health = client.get("/health")
        check(health.status_code == 200 and health.get_json()["status"] == "ready", "service health endpoint")

        tools = client.get("/api/tools").get_json()["tools"]
        check("spacing-align" in tools and "texture-ridge" in tools, "new operations are advertised")
        check(tools["spacing-align"]["group"] == "Surface detail", "alignment sits in the Surface detail group")

        ws = client.post("/api/workspaces", json={"title": "HTTP ripple", "location": "bench"}).get_json()
        ws_id = ws["id"]

        def upload(target_ws, frame):
            photo_buf, support_buf = png_upload(frame)
            response = client.post(
                f"/api/workspaces/{target_ws}/captures",
                data={"photo": (photo_buf, "ripple.png"), "support": (support_buf, "mask.png"),
                      "name": frame.metadata.name, "mm_per_pixel": "0.02",
                      "light_mode": "reflected", "glass_style": "clear"},
                content_type="multipart/form-data",
            )
            assert response.status_code == 201, response.get_json()
            return response.get_json()["id"]

        first = upload(ws_id, make_ripple_frame("rolled reflection A", seed=1))
        repeat = upload(ws_id, make_ripple_frame("rolled reflection repeat", seed=2))
        box = rect(10, 20, 210, 100)
        base_params = {
            "points": box, "row_a": 30, "row_b": 70, "origin_column": 23,
            "near_pitch_pixels": 20.0, "far_pitch_pixels": 24.0, "minimum_contrast": 0.02,
        }

        # toggle the two trade-offs without saving: coverage then prominence
        preview_coverage = client.post(
            f"/api/workspaces/{ws_id}/measure",
            json={"operation": "spacing-align", "captures": [first],
                  "params": dict(base_params, preference="coverage")}).get_json()
        preview_prominence = client.post(
            f"/api/workspaces/{ws_id}/measure",
            json={"operation": "spacing-align", "captures": [first],
                  "params": dict(base_params, preference="prominence")}).get_json()
        check(preview_coverage["report"]["statistics"]["preference"] == "coverage",
              "coverage preference is accepted and echoed")
        check(preview_prominence["report"]["statistics"]["preference"] == "prominence",
              "prominence preference is accepted and echoed")
        check(preview_coverage["report"]["statistics"]["adopted_pitch_pixels"] == 20.0
              and preview_prominence["report"]["statistics"]["adopted_pitch_pixels"] == 20.0,
              "both preferences adopt the same correct 20px grade on this image")
        alignment = preview_coverage["report"]["pitch_alignments"][0]
        check(all(set(row) == {"measured", "is_centre", "left_contrast",
                               "right_contrast", "centre_luminance"}
                   for row in (alignment["centres"][0]["row_a"], alignment["centres"][0]["row_b"])),
              "actual two-row column positions and shoulder readings are in the report")

        # save the adopted grade
        saved = client.post(
            f"/api/workspaces/{ws_id}/measure",
            json={"operation": "spacing-align", "captures": [first], "save": True,
                  "params": dict(base_params, preference="coverage")}).get_json()
        result_id = saved["id"]
        check(saved["report"]["adopted"]["pitch_pixels"] == 20.0, "adopted grade saved via HTTP")

        layers = client.get(f"/api/results/{result_id}/layers").get_json()["layers"]
        check("texture_centre" in layers, "saved alignment exposes the texture-centre overlay")
        view = client.get(f"/api/results/{result_id}/view.png?layer=texture_centre")
        check(view.status_code == 200 and view.mimetype == "image/png", "centre overlay renders as PNG")
        table = client.get(f"/api/results/{result_id}/table.csv?name=pitch_alignments")
        check(table.status_code == 200 and b"pitch_pixels" in table.data, "alignment table exports as CSV")

        # ridge check on the repeat shot, referencing the saved adopted finding
        adopted_col = saved["report"]["adopted"]["columns"][3]
        ridge_body = {
            "operation": "texture-ridge", "captures": [repeat],
            "params": {"points": box, "radius": 2.4, "rough_limit": 0.001,
                       "spacing_result_id": result_id, "ridge_row": 45,
                       "ridge_centre_column": adopted_col, "ridge_half_width": 3,
                       "ridge_contrast": 0.02},
        }
        ridge = client.post(f"/api/workspaces/{ws_id}/measure", json=ridge_body).get_json()
        rc = ridge["report"]["ridge_check"]
        check(rc["status"] == "confirmed_bright_ridge", "repeat-shot bright ridge confirmed over HTTP")
        check(ridge["report"]["statistics"]["coarse_patches"] >= 0
              and "texture_median" in ridge["report"]["statistics"],
              "original Surface microtexture roughness statistics are preserved")

        ridge_saved = client.post(
            f"/api/workspaces/{ws_id}/measure", json=dict(ridge_body, save=True)).get_json()
        ridge_id = ridge_saved["id"]
        ridge_layers = client.get(f"/api/results/{ridge_id}/layers").get_json()["layers"]
        check({"bright_ridge", "texture_centre"} <= set(ridge_layers),
              "ridge result exposes ridge and centre overlays")

        # reproduce both saved findings from their original captures
        for label, rid in (("alignment", result_id), ("ridge", ridge_id)):
            rerun = client.post(f"/api/results/{rid}/reproduce", json={}).get_json()
            check(rerun["match"] is True, f"{label} finding reproduces exactly")

        # failed ridge: bright left shoulder only
        bright = frame_with_bright_left_shoulder(
            make_ripple_frame("one shoulder", seed=5), 45, adopted_col, 3)
        bright_id = upload(ws_id, bright)
        failed = client.post(
            f"/api/workspaces/{ws_id}/measure",
            json={"operation": "texture-ridge", "captures": [bright_id],
                  "params": dict(ridge_body["params"])}).get_json()
        check(failed["report"]["ridge_check"]["status"] == "unconfirmed_single_or_no_shoulder",
              "single-shoulder ridge stays unconfirmed over HTTP")
        check(failed["report"]["ridge_check"]["roughness_sufficient"] is True,
              "roughness alone sufficient does not turn a one-shoulder ridge into a confirmation")

        # cross-survey reference must be refused
        other = client.post("/api/workspaces", json={"title": "Other", "location": ""}).get_json()
        other_upload = upload(other["id"], make_ripple_frame("other frame", seed=7))
        crossed = client.post(
            f"/api/workspaces/{other['id']}/measure",
            json={"operation": "texture-ridge", "captures": [other_upload],
                  "params": dict(ridge_body["params"])})
        check(crossed.status_code == 400, "a spacing finding from another survey is rejected")

        # review flow: the unconfirmed ridge would still have enough evidence,
        # but a finding with no adopted alignment cannot verify incorrectly
        review = client.post(f"/api/results/{ridge_id}/review",
                             json={"status": "verified", "revision": 0, "reviewer": "QX", "note": ""})
        check(review.status_code == 201, "confirmed ridge finding can be verified")

        # findings listing includes both new operations
        listing = client.get(f"/api/workspaces/{ws_id}/results").get_json()["results"]
        operations = {item["operation"] for item in listing}
        check({"spacing-align", "texture-ridge"} <= operations, "saved findings appear in the ledger")

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S)")
        sys.exit(1)
    print("ALL HTTP CHECKS PASSED")


if __name__ == "__main__":
    main()
