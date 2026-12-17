"""Comprehensive evaluation of tabletop color and instance detection (`aaltonomous.brain.colors`).

Evaluates `colors.find_objects` vs. `benchmarks.baselines.naive_hsv_detect` on:
1. Box-level IoU@0.50 and IoU@0.75 Precision / Recall / F1 across:
   - dev_testdata_boxes (13 frames, 79 objects)
   - heldout_clean (10 unseen video frames)
   - heldout_hard (16 unseen manipulation/prism frames)
   - heldout_all (26 unseen frames combined)
   - ood_closeup_venue (13 single-object close-up photos)
2. Count-only exact frame match vs. strict IoU+Color exact frame match (+ 36-frame test_colors parity).
3. Touching same-color object pairs (36 synthetic rendered pairs via `render.py`).
4. Photometric white-balance / Lab chromaticity shift and brightness multiplier sweeps.
5. Horizontal bin-row blanking dead-zone probe (`colors.py` lines 95-100).
6. Full-episode video spurious-color rate and single-thread CPU latency.
"""
from collections import Counter
import glob
import json
import os
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from aaltonomous.brain import render
from aaltonomous.brain.colors import BGR, find_objects, load as load_img
from benchmarks.baselines import naive_hsv_detect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT_PATH = os.path.join(ROOT, "benchmarks", "ground_truth.json")


def box_iou(a, b):
    """Intersection-over-Union of two [x, y, w, h] boxes."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def match_predictions(preds, gts, iou_thresh=0.5, require_color_key=None):
    """Optimal 1-to-1 matching between predicted Obj list and GT object dicts."""
    if not preds or not gts:
        return [], list(range(len(preds))), list(range(len(gts)))
    score = np.zeros((len(preds), len(gts)), dtype=float)
    for i, p in enumerate(preds):
        pbox = [p.x, p.y, p.w, p.h]
        for j, g in enumerate(gts):
            iou = box_iou(pbox, g["box"])
            ok_col = True if require_color_key is None else (p.color == g[require_color_key])
            if iou >= iou_thresh and ok_col:
                score[i, j] = iou + 1e-6
    ri, ci = linear_sum_assignment(-score)
    matched, mp, mg = [], set(), set()
    for i, j in zip(ri, ci):
        if score[i, j] > 0:
            matched.append((i, j, float(score[i, j] - 1e-6)))
            mp.add(i)
            mg.add(j)
    unmatched_p = [i for i in range(len(preds)) if i not in mp]
    unmatched_g = [j for j in range(len(gts)) if j not in mg]
    return matched, unmatched_p, unmatched_g


def _prf(tp, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def evaluate_split(items, detector_fn, resize_to_640=False, find_kw=None):
    """Evaluate a detector on a list of GT frame dicts."""
    find_kw = find_kw or {}
    sp_tp = sp_fp = sp_fn = 0
    cam_tp = cam_fp = cam_fn = 0
    cam75_tp = cam75_fp = cam75_fn = 0
    phys_tp = phys_fp = phys_fn = 0
    ious, centroid_errs = [], []
    per_color = {c: [0, 0, 0] for c in ("orange", "yellow", "blue", "black")}
    count_exact = strict_exact = 0

    for item in items:
        fp_path = os.path.join(ROOT, item["file"])
        img = load_img(fp_path, width=640) if resize_to_640 else cv2.imread(fp_path)
        preds = detector_fn(img, **find_kw)
        gts = item["objects"]

        # Spatial-only @0.50
        m_sp, up_sp, ug_sp = match_predictions(preds, gts, 0.50, None)
        sp_tp += len(m_sp)
        sp_fp += len(up_sp)
        sp_fn += len(ug_sp)
        for i, j, iou in m_sp:
            ious.append(iou)
            gx, gy, gw, gh = gts[j]["box"]
            centroid_errs.append(float(np.hypot(preds[i].cx - (gx + gw / 2), preds[i].cy - (gy + gh / 2))))

        # Joint Spatial + camera_color @0.50
        m_cam, up_cam, ug_cam = match_predictions(preds, gts, 0.50, "camera_color")
        cam_tp += len(m_cam)
        cam_fp += len(up_cam)
        cam_fn += len(ug_cam)
        for i, j, _ in m_cam:
            c = gts[j]["camera_color"]
            if c in per_color:
                per_color[c][0] += 1
        for i in up_cam:
            if preds[i].color in per_color:
                per_color[preds[i].color][1] += 1
        for j in ug_cam:
            c = gts[j]["camera_color"]
            if c in per_color:
                per_color[c][2] += 1

        # Joint Spatial + camera_color @0.75
        m75, up75, ug75 = match_predictions(preds, gts, 0.75, "camera_color")
        cam75_tp += len(m75)
        cam75_fp += len(up75)
        cam75_fn += len(ug75)

        # Joint Spatial + physical_color @0.50
        m_ph, up_ph, ug_ph = match_predictions(preds, gts, 0.50, "physical_color")
        phys_tp += len(m_ph)
        phys_fp += len(up_ph)
        phys_fn += len(ug_ph)

        if Counter(p.color for p in preds) == Counter(g["camera_color"] for g in gts):
            count_exact += 1
        if len(m_cam) == len(gts) == len(preds):
            strict_exact += 1

    per_color_metrics = {
        c: _prf(*vals) for c, vals in per_color.items() if sum(vals) > 0
    }
    return {
        "n_frames": len(items),
        "n_objects": sum(len(x["objects"]) for x in items),
        "spatial_iou50": _prf(sp_tp, sp_fp, sp_fn),
        "joint_cam_iou50": _prf(cam_tp, cam_fp, cam_fn),
        "joint_cam_iou75": _prf(cam75_tp, cam75_fp, cam75_fn),
        "joint_phys_iou50": _prf(phys_tp, phys_fp, phys_fn),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "mean_centroid_err_px": round(float(np.mean(centroid_errs)), 2) if centroid_errs else None,
        "count_exact_frames": f"{count_exact}/{len(items)}",
        "count_exact_rate": round(count_exact / max(len(items), 1), 4),
        "strict_iou_color_exact_frames": f"{strict_exact}/{len(items)}",
        "strict_exact_rate": round(strict_exact / max(len(items), 1), 4),
        "per_camera_color_iou50": per_color_metrics,
    }


def eval_36_testdata_count_only():
    """Verify the 35 head_*.jpg + phone_table.jpg count-only check vs. naive_hsv_detect."""
    frames = sorted(glob.glob(os.path.join(ROOT, "aaltonomous", "brain", "testdata", "head_*.jpg")))
    phone = os.path.join(ROOT, "aaltonomous", "brain", "testdata", "phone_table.jpg")
    targets = [(f, {"blue": 2, "orange": 2, "yellow": 2}) for f in frames] + [
        (phone, {"blue": 3, "orange": 3, "yellow": 3})
    ]
    res = {}
    for name, fn in (("find_objects", find_objects), ("naive_hsv", naive_hsv_detect)):
        exact, tp_sum, fp_sum, total = 0, 0, 0, 0
        for p, want in targets:
            got = Counter(o.color for o in fn(cv2.imread(p)))
            if got == want:
                exact += 1
            for c in set(want) | set(got):
                tp_sum += min(want.get(c, 0), got.get(c, 0))
                fp_sum += max(0, got.get(c, 0) - want.get(c, 0))
            total += sum(want.values())
        res[name] = {"exact_frames": f"{exact}/{len(targets)}", "count_recall": f"{tp_sum}/{total}", "count_fp": fp_sum}
    return res


def _clean_empty_table_backgrounds(W=640, H=480):
    """Build object-free 640x480 real-table canvases verified to yield 0 false positives."""
    p1 = cv2.imread(os.path.join(ROOT, "aaltonomous", "brain", "testdata", "phone_table.jpg"))
    p2 = cv2.imread(os.path.join(ROOT, "aaltonomous", "brain", "testdata", "head_05760.jpg"))
    raw_patches = [
        p1[310:440, 30:300],   # clean lower-left table area in phone_table
        p1[310:440, 440:630],  # clean lower-right table area in phone_table
        p2[220:420, 15:175],   # clean left table area in head_05760
    ]
    canvases = []
    for patch in raw_patches:
        c = cv2.resize(patch, (W, H), interpolation=cv2.INTER_LINEAR)
        assert find_objects(c) == [], f"Background patch leaked objects: {find_objects(c)}"
        canvases.append(c)
    return canvases


def make_touching_pairs(n_pairs=36):
    """Render synthetic touching same-color object pairs onto verified empty real-table canvases."""
    rng = np.random.default_rng(42)
    bgs = _clean_empty_table_backgrounds()
    pairs = []
    # 3 shapes x 3 colors x 4 spacings (36 scenes)
    colors_rgb = {
        "orange": (25, 115, 240),
        "yellow": (55, 225, 240),
        "blue": (225, 95, 85),
    }
    spacings_px = [48, 54, 60, 66]  # object renders ~45-58 px wide -> 48..66 px creates touching/slight overlap
    W, H = 640, 480
    for idx in range(n_pairs):
        shape_a = render.SHAPES[idx % 3]
        shape_b = render.SHAPES[(idx // 3) % 3]
        col = ("orange", "yellow", "blue")[(idx // 9) % 3]
        sep = spacings_px[idx % 4]
        bg = bgs[idx % len(bgs)].astype(float)
        if idx % 2 == 1:
            bg = bg[:, ::-1].copy()
        cx, cy = W // 2 + int(rng.integers(-30, 31)), H // 2 + int(rng.integers(-20, 21))
        ang = rng.uniform(0, np.pi)
        dx, dy = int(round(sep / 2 * np.cos(ang))), int(round(sep / 2 * np.sin(ang)))
        canvas = bg.copy()
        gt_boxes = []
        bgr_col = np.array(colors_rgb[col], dtype=float)
        for sx, sy, sh in ((cx - dx, cy - dy, shape_a), (cx + dx, cy + dy, shape_b)):
            m = render.pose(sh, rng)
            R, eye = render.camera(np.random.default_rng(100 + idx * 2 + (1 if sx > cx else 0)))
            pc = (m.reshape(-1, 3) - eye) @ R.T
            f = 55.0 * pc[:, 2].mean() / 0.045
            uv = (pc[:, :2] / pc[:, 2:] * f + np.array([sx, sy])).reshape(-1, 3, 2)
            normals = np.cross(m[:, 1] - m[:, 0], m[:, 2] - m[:, 0])
            normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
            facing = ((m[:, 0] - eye) * normals).sum(1) < 0
            light = np.array([0.2, -0.2, 1.0]); light /= np.linalg.norm(light)
            mask = np.zeros((H, W), np.uint8)
            for tri, n in zip(uv[facing], normals[facing]):
                k = 0.45 + 0.55 * max(0.0, float(n @ light))
                cv2.fillConvexPoly(canvas, np.int32(np.round(tri)), (bgr_col * k).tolist())
                cv2.fillConvexPoly(mask, np.int32(np.round(tri)), 1)
            x, y, w, h = cv2.boundingRect(mask)
            gt_boxes.append({"box": [x, y, w, h], "camera_color": col, "physical_color": col, "shape": sh})
        img = np.clip(canvas, 0, 255).astype(np.uint8)
        pairs.append({"img": img, "objects": gt_boxes, "spacing": sep})
    return pairs


def eval_touching_pairs():
    pairs = make_touching_pairs(36)
    res = {}
    for name, fn in (("find_objects", find_objects), ("naive_hsv", naive_hsv_detect)):
        exact_cnt = strict_cnt = tp = fp = fn_c = 0
        ious = []
        for p in pairs:
            preds = fn(p["img"])
            gts = p["objects"]
            if len(preds) == len(gts) and all(pr.color == gts[0]["camera_color"] for pr in preds):
                exact_cnt += 1
            m, up, ug = match_predictions(preds, gts, 0.50, "camera_color")
            tp += len(m)
            fp += len(up)
            fn_c += len(ug)
            ious.extend(iou for _, _, iou in m)
            if len(m) == len(gts) == len(preds):
                strict_cnt += 1
        res[name] = {
            "n_scenes": len(pairs),
            "exact_count_scenes": f"{exact_cnt}/{len(pairs)}",
            "strict_iou50_scenes": f"{strict_cnt}/{len(pairs)}",
            "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
            **_prf(tp, fp, fn_c),
        }
    return res, pairs


def eval_photometric_sweep(dev_items):
    """Lab chromaticity (white-balance) and brightness scaling sweeps on dev_testdata_boxes."""
    imgs = [(cv2.imread(os.path.join(ROOT, it["file"])), it["objects"]) for it in dev_items]
    wb_sweep = []
    for delta in (-20, -10, -5, 0, 5, 10, 20):
        tp = fp = fn_c = 0
        for im, gts in imgs:
            lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.int16)
            lab[..., 1] = np.clip(lab[..., 1] + delta, 0, 255)
            lab[..., 2] = np.clip(lab[..., 2] + delta, 0, 255)
            shifted = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            preds = find_objects(shifted)
            m, up, ug = match_predictions(preds, gts, 0.50, "camera_color")
            tp += len(m); fp += len(up); fn_c += len(ug)
        wb_sweep.append({"delta_ab": delta, **_prf(tp, fp, fn_c)})

    bright_sweep = []
    for scale in (0.4, 0.6, 0.8, 1.0, 1.25, 1.5):
        tp = fp = fn_c = 0
        for im, gts in imgs:
            scaled = np.clip(im.astype(np.float32) * scale, 0, 255).astype(np.uint8)
            preds = find_objects(scaled)
            m, up, ug = match_predictions(preds, gts, 0.50, "camera_color")
            tp += len(m); fp += len(up); fn_c += len(ug)
        bright_sweep.append({"brightness_scale": scale, **_prf(tp, fp, fn_c)})
    return {"lab_chromaticity_shift": wb_sweep, "brightness_scale": bright_sweep}


def eval_bin_row_deadzone():
    """Probe horizontal row-blanking dead-zone (colors.py lines 95-100) for red, orange, and yellow patches."""
    base = cv2.imread(os.path.join(ROOT, "aaltonomous", "brain", "testdata", "head_00000.jpg"))
    # Crop real orange & yellow objects; build a crimson-red patch matching the bin mask hue (H=4)
    orange_patch = base[355:425, 398:458].copy()
    yellow_patch = base[280:345, 505:565].copy()
    red_hsv = cv2.cvtColor(orange_patch, cv2.COLOR_BGR2HSV)
    red_hsv[..., 0] = 4
    red_patch = cv2.cvtColor(red_hsv, cv2.COLOR_HSV2BGR)
    # Place patch on the left table area (x=45..105, horizontally left of bins) across y=60..405
    results = []
    for y_ctr in range(60, 410, 15):
        row_info = {"y": y_ctr}
        for cname, patch in (("red", red_patch), ("orange", orange_patch), ("yellow", yellow_patch)):
            im = base.copy()
            ph, pw = patch.shape[:2]
            y0, x0 = y_ctr - ph // 2, 45
            im[y0:y0 + ph, x0:x0 + pw] = patch
            preds = find_objects(im)
            hit = any(p.color == cname and abs(p.cx - (x0 + pw / 2)) < 35 and abs(p.cy - y_ctr) < 35
                      for p in preds)
            row_info[f"{cname}_detected"] = hit
        results.append(row_info)
    red_rows = [r["y"] for r in results if not r["red_detected"]]
    orange_rows = [r["y"] for r in results if not r["orange_detected"]]
    yellow_rows = [r["y"] for r in results if not r["yellow_detected"]]
    return {
        "n_tested_y_positions": len(results),
        "red_dropped_count": len(red_rows),
        "red_dropped_y": red_rows,
        "orange_dropped_count": len(orange_rows),
        "orange_dropped_y": orange_rows,
        "yellow_dropped_count": len(yellow_rows),
        "yellow_dropped_y": yellow_rows,
    }


def eval_video_stability_and_latency():
    """Measure spurious out-of-palette detections across cam_high.mp4 & drop2/head.mp4 + CPU FPS."""
    videos = [
        ("g1_pick_cube/cam_high.mp4", os.path.join(ROOT, "data", "g1_pick_cube", "cam_high.mp4")),
        ("drop2/head.mp4", os.path.join(ROOT, "data", "drop2", "head.mp4")),
    ]
    allowed = {"orange", "yellow", "blue"}
    video_stats = {}
    latency_frames = []
    for name, vp in videos:
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        sampled = spurious = total_objs = 0
        idx = 0
        while True:
            if idx % 30 != 0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            if len(latency_frames) < 200:
                latency_frames.append(frame)
            objs = find_objects(frame)
            sampled += 1
            total_objs += len(objs)
            if any(o.color not in allowed for o in objs):
                spurious += 1
            idx += 1
        cap.release()
        video_stats[name] = {
            "sampled_frames": sampled,
            "spurious_color_frames": spurious,
            "spurious_rate": round(spurious / max(sampled, 1), 4),
            "mean_objects_per_frame": round(total_objs / max(sampled, 1), 2),
        }

    # Latency benchmark on 200 frames
    if not latency_frames:
        latency_frames = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(ROOT, "aaltonomous", "brain", "testdata", "head_*.jpg")))] * 6
    times_ms = []
    for f in latency_frames[:200]:
        t0 = time.perf_counter()
        find_objects(f)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms)
    return {
        "videos": video_stats,
        "cpu_latency_ms": {
            "n_frames": len(arr),
            "mean": round(float(arr.mean()), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "fps": round(1000.0 / float(arr.mean()), 1),
        },
    }


def run():
    gt = json.load(open(GT_PATH, encoding="utf-8"))
    heldout_all = gt["heldout_frames"]
    heldout_clean = [x for x in heldout_all if x["difficulty"] == "clean"]
    heldout_hard = [x for x in heldout_all if x["difficulty"] == "hard"]

    splits = {
        "dev_testdata_boxes": (gt["dev_testdata_boxes"], False, {}),
        "heldout_clean": (heldout_clean, False, {}),
        "heldout_hard": (heldout_hard, False, {}),
        "heldout_all": (heldout_all, False, {}),
        "ood_closeup_default": (gt["ood_closeup_venue"], True, {}),
        "ood_closeup_achromatic": (gt["ood_closeup_venue"], True, {"achromatic": True}),
    }
    split_results = {}
    for sname, (items, r640, kw) in splits.items():
        split_results[sname] = {
            "find_objects": evaluate_split(items, find_objects, resize_to_640=r640, find_kw=kw),
            "naive_hsv": evaluate_split(items, naive_hsv_detect, resize_to_640=r640),
        }

    touching_res, _ = eval_touching_pairs()
    return {
        "testdata_36_count_only": eval_36_testdata_count_only(),
        "splits": split_results,
        "touching_same_color_36": touching_res,
        "photometric_sweep": eval_photometric_sweep(gt["dev_testdata_boxes"]),
        "bin_row_deadzone_probe": eval_bin_row_deadzone(),
        "video_stability_and_latency": eval_video_stability_and_latency(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
