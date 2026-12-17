"""Comprehensive evaluation of 3D shape classification (`shapes.py` / `shapes.onnx`),
shape-sorter lid detection (`lid.py`), and temporal tracking (`track.py`).

Evaluates:
1. `shapes.classify` standalone (Oracle GT boxes) vs. End-to-End (`find_objects -> classify`) on:
   - dev_testdata_boxes (79 objects)
   - heldout_all (124 objects, split into clean & hard; includes real G1 head-camera prisms)
   - ood_closeup_venue (13 close-up venue objects, incl. 3 purple prisms and 4 black cubes)
   Includes 3x3 confusion matrix, Macro-F1, ECE (10 bins), >=0.70 confidence gate,
   post-split touching degradation (36 contact scenes), perturbation sweep, and CPU latency.
2. `lid.find_lid`: 63 open-box specificity frames, real & unseen lid photos + slanted videos,
   and 60 randomized synthetic 3D poses for XY/Z/Yaw MAE and filled-hole slant audit.
3. `track.Tracker` & `Watcher`: ID stability, flicker suppression, temporal shape-voting
   consistency vs. single-frame classification across 6 real episode segments, and feed() latency.
"""
import glob
import json
import os
import time
from collections import Counter

import cv2
import numpy as np

from aaltonomous.brain import render, shapes
from aaltonomous.brain.calibrate import TABLE_Z
from aaltonomous.brain.colors import Obj, find_objects, load as load_img
from aaltonomous.brain.lid import find_lid
from aaltonomous.brain.test_lid import scene as lid_scene, turn as angle_diff
from aaltonomous.brain.track import Tracker, Watcher, detect as track_detect
from benchmarks.eval_colors import make_touching_pairs, match_predictions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT_PATH = os.path.join(ROOT, "benchmarks", "ground_truth.json")
SHAPES = list(render.SHAPES)


def _classification_metrics(y_true, y_pred, probs=None):
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    f1s = []
    for k, name in enumerate(SHAPES):
        tp = int(cm[k, k])
        fp = int(cm[:, k].sum() - tp)
        fn = int(cm[k, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        per_class[name] = {"support": int(cm[k, :].sum()), "tp": tp, "fp": fp, "fn": fn,
                           "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
    out = {
        "n": n,
        "accuracy": round(float(np.mean(np.array(y_true) == np.array(y_pred))), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
        "per_class": per_class,
    }
    if probs is not None and len(probs) == n:
        confs = np.asarray(probs, dtype=float)
        correct = (np.array(y_true) == np.array(y_pred)).astype(float)
        ece = 0.0
        bins = np.linspace(0.0, 1.0, 11)
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (confs > b0) & (confs <= b1) if b0 > 0 else (confs >= b0) & (confs <= b1)
            if mask.any():
                ece += (mask.sum() / n) * abs(correct[mask].mean() - confs[mask].mean())
        hi = confs >= 0.70
        out["ece_10bins"] = round(float(ece), 4)
        out["mean_conf_correct"] = round(float(confs[correct == 1].mean()), 4) if (correct == 1).any() else None
        out["mean_conf_wrong"] = round(float(confs[correct == 0].mean()), 4) if (correct == 0).any() else None
        out["conf_ge_070_coverage"] = round(float(hi.mean()), 4)
        out["conf_ge_070_accuracy"] = round(float(correct[hi].mean()), 4) if hi.any() else None
    return out


def _prf(tp, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def eval_shapes_on_split(items, resize_to_640=False):
    """Evaluate Oracle GT crops AND End-to-End (find_objects -> shapes.classify) on a split."""
    oracle_true, oracle_pred, oracle_conf = [], [], []
    cond_true, cond_pred, cond_conf = [], [], []
    e2e_sh_tp = e2e_sh_fp = e2e_sh_fn = 0
    e2e_joint_tp = e2e_joint_fp = e2e_joint_fn = 0

    for it in items:
        fp_path = os.path.join(ROOT, it["file"])
        img = load_img(fp_path, width=640) if resize_to_640 else cv2.imread(fp_path)
        gts = it["objects"]
        if not gts:
            continue

        # 1. Oracle GT box crops
        gt_objs = [Obj(g["camera_color"], *g["box"], g["box"][2] * g["box"][3],
                       g["box"][0] + g["box"][2] / 2, g["box"][1] + g["box"][3] / 2) for g in gts]
        gt_res = shapes.classify(img, gt_objs)
        for g, (ps, conf) in zip(gts, gt_res):
            oracle_true.append(SHAPES.index(g["shape"]))
            oracle_pred.append(SHAPES.index(ps))
            oracle_conf.append(conf)

        # 2. End-to-End find_objects -> shapes.classify
        det_objs = find_objects(img)
        det_res = shapes.classify(img, det_objs)
        m, up, ug = match_predictions(det_objs, gts, 0.50, None)
        for i, j, _ in m:
            ps, conf = det_res[i]
            cond_true.append(SHAPES.index(gts[j]["shape"]))
            cond_pred.append(SHAPES.index(ps))
            cond_conf.append(conf)
            if ps == gts[j]["shape"]:
                e2e_sh_tp += 1
                if det_objs[i].color == gts[j]["camera_color"]:
                    e2e_joint_tp += 1
                else:
                    e2e_joint_fp += 1
                    e2e_joint_fn += 1
            else:
                e2e_sh_fp += 1
                e2e_sh_fn += 1
                e2e_joint_fp += 1
                e2e_joint_fn += 1
        e2e_sh_fp += len(up)
        e2e_sh_fn += len(ug)
        e2e_joint_fp += len(up)
        e2e_joint_fn += len(ug)

    return {
        "oracle_gt_boxes": _classification_metrics(oracle_true, oracle_pred, oracle_conf),
        "e2e_conditional_on_matched_det": _classification_metrics(cond_true, cond_pred, cond_conf),
        "e2e_shape_iou50": _prf(e2e_sh_tp, e2e_sh_fp, e2e_sh_fn),
        "e2e_color_and_shape_iou50": _prf(e2e_joint_tp, e2e_joint_fp, e2e_joint_fn),
    }


def eval_post_split_contact_shapes():
    """Compare Oracle GT shape accuracy vs. post-k-means-split detector shape accuracy on 36 touching pairs."""
    pairs = make_touching_pairs(36)
    ora_t, ora_p, det_t, det_p = [], [], [], []
    for p in pairs:
        im, gts = p["img"], p["objects"]
        gt_objs = [Obj(g["camera_color"], *g["box"], 1, 0, 0) for g in gts]
        for g, (ps, _) in zip(gts, shapes.classify(im, gt_objs)):
            ora_t.append(SHAPES.index(g["shape"]))
            ora_p.append(SHAPES.index(ps))
        det_objs = find_objects(im)
        det_res = shapes.classify(im, det_objs)
        m, _, _ = match_predictions(det_objs, gts, 0.50, None)
        for i, j, _ in m:
            det_t.append(SHAPES.index(gts[j]["shape"]))
            det_p.append(SHAPES.index(det_res[i][0]))
    return {
        "oracle_isolated_gt_boxes": _classification_metrics(ora_t, ora_p),
        "after_find_objects_split": _classification_metrics(det_t, det_p),
    }


def eval_shape_perturbations(dev_items):
    """Test robustness of shapes.classify on dev_testdata_boxes under box shift, scale, blur, and JPEG loss."""
    loaded = [(cv2.imread(os.path.join(ROOT, it["file"])), it["objects"]) for it in dev_items]

    def score(transform_img=None, box_fn=None):
        yt, yp = [], []
        for im, gts in loaded:
            im2 = transform_img(im) if transform_img else im
            objs = []
            for g in gts:
                x, y, w, h = box_fn(g["box"]) if box_fn else g["box"]
                objs.append(Obj(g["camera_color"], int(x), int(y), int(max(4, w)), int(max(4, h)), 1, 0, 0))
            res = shapes.classify(im2, objs)
            for g, (ps, _) in zip(gts, res):
                yt.append(SHAPES.index(g["shape"]))
                yp.append(SHAPES.index(ps))
        m = _classification_metrics(yt, yp)
        return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    shift_sweep = [{"shift_frac": f, **score(box_fn=lambda b, f=f: (b[0] + f * b[2], b[1] + f * b[3], b[2], b[3]))}
                   for f in (0.0, 0.10, 0.20, 0.30)]
    scale_sweep = [{"box_scale": s, **score(box_fn=lambda b, s=s: (
        b[0] + (1 - s) * b[2] / 2, b[1] + (1 - s) * b[3] / 2, b[2] * s, b[3] * s))}
        for s in (0.75, 1.0, 1.25, 1.5)]
    blur_sweep = [{"blur_sigma": sig, **score(transform_img=(None if sig == 0 else
                  lambda im, sig=sig: cv2.GaussianBlur(im, (0, 0), sig)))}
                  for sig in (0.0, 1.0, 2.0, 3.0)]
    jpeg_sweep = [{"jpeg_quality": q, **score(transform_img=lambda im, q=q: cv2.imdecode(
        cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1))}
        for q in (95, 50, 20, 10)]
    return {"box_shift": shift_sweep, "box_scale": scale_sweep, "gaussian_blur": blur_sweep, "jpeg_quality": jpeg_sweep}


def eval_shapes_latency():
    im = cv2.imread(os.path.join(ROOT, "aaltonomous", "brain", "testdata", "head_00000.jpg"))
    objs = find_objects(im)
    shapes.classify(im, objs)  # warm up ONNX load
    out = {}
    for label, sub in (("batch_1", objs[:1]), ("batch_6", objs), ("batch_9", (objs * 2)[:9])):
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            shapes.classify(im, sub)
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ts)
        out[label] = {"mean_ms": round(float(arr.mean()), 3),
                      "p50_ms": round(float(np.percentile(arr, 50)), 3),
                      "p95_ms": round(float(np.percentile(arr, 95)), 3)}
    return out


def eval_lid_comprehensive(gt):
    """Evaluate lid.find_lid on open-box specificity, real/unseen lid photos + videos, and 60 3D synthetic poses."""
    # 1. Open-box specificity: 41 testdata open frames + 20 newly sampled heldout frames + 2 open venue_media photos
    open_paths = (
        sorted(glob.glob(os.path.join(ROOT, "aaltonomous", "brain", "testdata", "head_*.jpg")))
        + sorted(glob.glob(os.path.join(ROOT, "aaltonomous", "brain", "testdata", "drop2_*.jpg")))
        + [os.path.join(ROOT, x["file"]) for x in gt["heldout_frames"] if "heldout_frames" in x["file"]]
        + [os.path.join(ROOT, x["file"]) for x in gt["heldout_lids"] if not x["has_lid"]]
    )
    open_fps = []
    for p in open_paths:
        im = load_img(p, width=640) if "venue_media" in p else cv2.imread(p)
        if find_lid(im) is not None:
            open_fps.append(os.path.relpath(p, ROOT))

    # 2. Real lid photos (testdata 7 + unseen 3)
    real_checks = []
    td_lids = [
        ("aaltonomous/brain/testdata/lid_white.jpg", "center", ["cube", "cylinder", "prism"]),
        ("aaltonomous/brain/testdata/lid_black.jpg", "center", ["cube", "cylinder", "prism"]),
        ("aaltonomous/brain/testdata/lid_three_boxes.jpg", "right", ["cube", "cylinder", "prism"]),
        ("aaltonomous/brain/testdata/lid_slanted.jpg", "left", ["prism"]),
        ("aaltonomous/brain/testdata/lid_video1_100.jpg", "left", ["prism"]),
        ("aaltonomous/brain/testdata/lid_video2_030.jpg", "left", ["prism"]),
        ("aaltonomous/brain/testdata/lid_video2_200.jpg", "left", ["prism"]),
    ]
    for rel, exp_box, exp_holes in td_lids:
        lid = find_lid(load_img(os.path.join(ROOT, rel)), T=False)
        got_holes = sorted(h.shape for h in lid.holes) if lid else []
        real_checks.append({
            "file": rel, "split": "testdata", "expected_box": exp_box,
            "got_box": lid.box if lid else None, "expected_holes": exp_holes, "got_holes": got_holes,
            "exact_match": bool(lid and lid.box == exp_box and got_holes == sorted(exp_holes)),
        })
    for item in gt["heldout_lids"]:
        if not item["has_lid"]:
            continue
        lid = find_lid(load_img(os.path.join(ROOT, item["file"])), T=False)
        got_holes = sorted(h.shape for h in lid.holes) if lid else []
        real_checks.append({
            "file": item["file"], "split": "heldout_unseen", "expected_box": item["box"],
            "got_box": lid.box if lid else None, "expected_holes": sorted(item["visible_holes"]),
            "got_holes": got_holes,
            "exact_match": bool(lid and lid.box == item["box"] and got_holes == sorted(item["visible_holes"])),
        })

    # 3. Slanted real lid videos (benchmarks/venue_media/lid_slanted_*.mp4)
    lid_videos = sorted(glob.glob(os.path.join(ROOT, "benchmarks", "venue_media", "lid_slanted_*.mp4")))
    video_lid_stats = {}
    for vp in lid_videos:
        cap = cv2.VideoCapture(vp)
        idx = sampled = detected = prism_ok = box_left_ok = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % 15 == 0:
                sampled += 1
                im = cv2.resize(frame, (640, round(frame.shape[0] * 640 / frame.shape[1])), interpolation=cv2.INTER_AREA)
                lid = find_lid(im, T=False)
                if lid is not None:
                    detected += 1
                    if lid.box == "left":
                        box_left_ok += 1
                    if lid.hole("prism") is not None:
                        prism_ok += 1
            idx += 1
        cap.release()
        video_lid_stats[os.path.basename(vp)] = {
            "sampled_frames": sampled, "lid_detected": detected,
            "box_left_correct": box_left_ok, "prism_hole_detected": prism_ok,
        }

    # 4. 60 randomized synthetic 3D poses via test_lid.scene
    rng = np.random.default_rng(7)
    xy_errs_mm, z_errs_mm, yaw_errs_deg, times_ms = [], [], [], []
    lid_found = box_correct = 0
    fill_all3_total = fill_all3_ok = fill_lt3_total = fill_lt3_ok = 0
    for k in range(60):
        top = float(rng.uniform(0.02, 0.085))
        yaw = float(rng.uniform(-np.radians(40), np.radians(40)))
        box = ("left", "center", "right")[k % 3]
        lid_col = (40, 40, 40) if k % 2 == 0 else (225, 230, 230)
        fill_shape = (None, "cube", "cylinder", "prism")[k % 4]
        im, truth = lid_scene(top, yaw, box=box, lid_bgr=lid_col, fill=fill_shape, seed=k)
        t0 = time.perf_counter()
        lid = find_lid(im)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if lid is None:
            continue
        lid_found += 1
        if lid.box == box:
            box_correct += 1
        z_errs_mm.append(abs((lid.z - TABLE_Z) - top) * 1000.0)
        for h in lid.holes:
            tx, ty = truth[h.shape]
            xy_errs_mm.append(float(np.hypot(h.x - tx, h.y - ty) * 1000.0))
            if h.shape == "cube":
                yaw_errs_deg.append(float(np.degrees(angle_diff(h.yaw, yaw, np.pi / 2))))
            elif h.shape == "prism":
                yaw_errs_deg.append(float(np.degrees(angle_diff(h.yaw, yaw + np.pi / 2, 2 * np.pi / 3))))
        if fill_shape is not None and lid.hole(fill_shape) is not None:
            if len(lid.holes) >= 3:
                fill_all3_total += 1
                if lid.hole(fill_shape).filled:
                    fill_all3_ok += 1
            else:
                fill_lt3_total += 1
                if lid.hole(fill_shape).filled:
                    fill_lt3_ok += 1

    return {
        "open_box_false_positives": f"{len(open_fps)}/{len(open_paths)}",
        "open_box_fp_files": open_fps,
        "real_lid_photos": real_checks,
        "real_lid_testdata_exact": f"{sum(r['exact_match'] for r in real_checks if r['split']=='testdata')}/7",
        "real_lid_unseen_exact": f"{sum(r['exact_match'] for r in real_checks if r['split']=='heldout_unseen')}/3",
        "real_slanted_videos": video_lid_stats,
        "synthetic_3d_poses_60": {
            "lid_detected": f"{lid_found}/60",
            "box_correct": f"{box_correct}/60",
            "xy_mae_mm": round(float(np.mean(xy_errs_mm)), 2) if xy_errs_mm else None,
            "xy_p95_mm": round(float(np.percentile(xy_errs_mm, 95)), 2) if xy_errs_mm else None,
            "z_mae_mm": round(float(np.mean(z_errs_mm)), 2) if z_errs_mm else None,
            "z_p95_mm": round(float(np.percentile(z_errs_mm, 95)), 2) if z_errs_mm else None,
            "yaw_mae_deg": round(float(np.mean(yaw_errs_deg)), 2) if yaw_errs_deg else None,
            "filled_recall_3_holes_visible": f"{fill_all3_ok}/{fill_all3_total}",
            "filled_recall_lt3_holes_visible": f"{fill_lt3_ok}/{fill_lt3_total}",
            "latency_mean_ms": round(float(np.mean(times_ms)), 1),
            "latency_p95_ms": round(float(np.percentile(times_ms, 95)), 1),
        },
    }


def eval_tracker_segments():
    """Evaluate Tracker stability, flicker suppression, shape voting, and Watcher throughput on real video clips."""
    segments = []
    g1_vid = os.path.join(ROOT, "data", "g1_pick_cube", "cam_high.mp4")
    starts_path = os.path.join(ROOT, "data", "g1_pick_cube", "episode_starts.json")
    if os.path.exists(g1_vid) and os.path.exists(starts_path):
        starts = json.load(open(starts_path))
        for ep in (0, 2, 4):
            segments.append((f"g1_ep{ep}", g1_vid, starts[ep], 90))
    drop2_vid = os.path.join(ROOT, "data", "drop2", "head.mp4")
    if os.path.exists(drop2_vid):
        for s in (0, 2000, 8500):
            segments.append((f"drop2_f{s}", drop2_vid, s, 90))

    seg_results = []
    sample_frames = []
    for seg_name, vp, f0, n_frames in segments:
        cap = cv2.VideoCapture(vp)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        tr = Tracker()
        raw_counts, tr_counts = [], []
        raw_shapes_by_frame = []
        track_shape_history = {}
        for k in range(n_frames):
            ok, frame = cap.read()
            if not ok:
                break
            if len(sample_frames) < 60:
                sample_frames.append(frame)
            objs, shs = track_detect(frame)
            tracks = tr.update(objs, shs)
            raw_counts.append(len(objs))
            tr_counts.append(len(tracks))
            raw_shapes_by_frame.append([s[0] if s else None for s in shs])
            for t in tracks:
                track_shape_history.setdefault(t.id, []).append(t.shape)
        cap.release()
        # Measure temporal shape flip rate on confirmed tracks vs raw frames
        track_flips = track_steps = 0
        for tid, seq in track_shape_history.items():
            clean_seq = [x for x in seq if x is not None]
            for a, b in zip(clean_seq[:-1], clean_seq[1:]):
                track_steps += 1
                if a != b:
                    track_flips += 1
        gone_events = [e for e in tr.events if e.startswith("gone ")]
        seg_results.append({
            "segment": seg_name,
            "frames": len(raw_counts),
            "raw_count_min_max": [int(min(raw_counts)), int(max(raw_counts))],
            "confirmed_count_after_warmup": int(Counter(tr_counts[10:]).most_common(1)[0][0]) if len(tr_counts) > 10 else 0,
            "confirmed_tracks_count_std": round(float(np.std(tr_counts[10:])), 3) if len(tr_counts) > 10 else 0.0,
            "raw_count_std": round(float(np.std(raw_counts[10:])), 3) if len(raw_counts) > 10 else 0.0,
            "unique_track_ids_created": tr.next_id,
            "gone_events_during_clip": len(gone_events),
            "confirmed_track_shape_flip_rate": round(track_flips / max(track_steps, 1), 4),
        })

    # Watcher async overhead
    watcher_stats = {}
    if sample_frames:
        w = Watcher()
        feed_us = []
        try:
            for f in sample_frames * 2:
                t0 = time.perf_counter()
                w.feed(f)
                feed_us.append((time.perf_counter() - t0) * 1e6)
                time.sleep(0.033)
            watcher_stats = {
                "feed_mean_us": round(float(np.mean(feed_us)), 2),
                "feed_p99_us": round(float(np.percentile(feed_us, 99)), 2),
                "background_hz": round(float(w.hz), 1),
                "final_tracked_objects": len(w.objects),
            }
        finally:
            w.stop()

    return {"segments": seg_results, "watcher": watcher_stats}


def run():
    gt = json.load(open(GT_PATH, encoding="utf-8"))
    heldout_all = gt["heldout_frames"]
    heldout_clean = [x for x in heldout_all if x["difficulty"] == "clean"]
    heldout_hard = [x for x in heldout_all if x["difficulty"] == "hard"]

    dev_shapes_json_79 = [
        {**it, "objects": [o for o in it["objects"] if not o.get("omitted_in_shapes_json")]}
        for it in gt["dev_testdata_boxes"]
    ]
    shape_splits = {
        "shapes_json_79": eval_shapes_on_split(dev_shapes_json_79, resize_to_640=False),
        "dev_testdata_boxes": eval_shapes_on_split(gt["dev_testdata_boxes"], resize_to_640=False),
        "heldout_clean": eval_shapes_on_split(heldout_clean, resize_to_640=False),
        "heldout_hard": eval_shapes_on_split(heldout_hard, resize_to_640=False),
        "heldout_all": eval_shapes_on_split(heldout_all, resize_to_640=False),
        "ood_closeup_venue": eval_shapes_on_split(gt["ood_closeup_venue"], resize_to_640=True),
    }

    return {
        "shapes": {
            "splits": shape_splits,
            "post_split_contact_36": eval_post_split_contact_shapes(),
            "perturbations_dev": eval_shape_perturbations(gt["dev_testdata_boxes"]),
            "cpu_latency_ms": eval_shapes_latency(),
        },
        "lid": eval_lid_comprehensive(gt),
        "track": eval_tracker_segments(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
