"""Master reproducible benchmark runner for `aaltonomous.brain`.

Usage:
    python -m benchmarks.run_all            # run vision + lid/track + live Ollama LLM benchmarks
    python -m benchmarks.run_all --skip-llm # run offline vision + lid/track benchmarks only

Writes complete structured metrics to `benchmarks/results.json`.
"""
import argparse
import json
import os
import sys
import urllib.request

from aaltonomous.brain import llm
from benchmarks import eval_colors, eval_llm, eval_shapes_lid_track

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(ROOT, "benchmarks", "results.json")


def _ollama_up():
    try:
        urllib.request.urlopen(llm.URL, timeout=2)
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description="Run reproducible evaluation benchmarks for aaltonomous.brain")
    ap.add_argument("--skip-llm", action="store_true", help="Skip live Ollama LLM evaluation")
    args = ap.parse_args()

    print("[1/3] Evaluating color & tabletop instance detection...", flush=True)
    color_res = eval_colors.run()

    print("[2/3] Evaluating 3D shape classifier, lid detector & temporal tracker...", flush=True)
    slt_res = eval_shapes_lid_track.run()

    llm_res = None
    if not args.skip_llm:
        if _ollama_up():
            print(f"[3/3] Evaluating live LLM instruction grounding ({llm.MODEL})...", flush=True)
            llm_res = eval_llm.run()
        else:
            print(f"[3/3] SKIPPED live LLM evaluation: Ollama not reachable at {llm.URL}", file=sys.stderr, flush=True)
            llm_res = {"skipped": f"Ollama not reachable at {llm.URL}"}
    else:
        print("[3/3] Skipped live LLM evaluation (--skip-llm).", flush=True)
        if os.path.exists(RESULTS_PATH):
            prev = json.load(open(RESULTS_PATH, encoding="utf-8")).get("llm")
            llm_res = prev if isinstance(prev, dict) and "overall_85_exact" in prev else {"skipped": "--skip-llm"}
        else:
            llm_res = {"skipped": "--skip-llm"}

    out = {"colors": color_res, **slt_res, "llm": llm_res}
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved complete benchmark results to {RESULTS_PATH}", flush=True)

    # Print concise summary
    print("\n=== SUMMARY ===")
    for sname, sres in color_res["splits"].items():
        fo = sres["find_objects"]["joint_cam_iou50"]
        nv = sres["naive_hsv"]["joint_cam_iou50"]
        print(f"Color [{sname:22s}]: find_objects F1={fo['f1']:.3f} (P={fo['precision']:.3f}, R={fo['recall']:.3f})"
              f" | naive_hsv F1={nv['f1']:.3f}")
    for sname, sres in slt_res["shapes"]["splits"].items():
        ora = sres["oracle_gt_boxes"]
        e2e = sres["e2e_color_and_shape_iou50"]
        print(f"Shape [{sname:22s}]: oracle acc={ora['accuracy']:.3f} macro_F1={ora['macro_f1']:.3f}"
              f" | e2e joint(color+shape) F1={e2e['f1']:.3f}")
    print(f"Lid   : open-box FP={slt_res['lid']['open_box_false_positives']}, "
          f"testdata={slt_res['lid']['real_lid_testdata_exact']}, "
          f"unseen={slt_res['lid']['real_lid_unseen_exact']}, "
          f"3D XY MAE={slt_res['lid']['synthetic_3d_poses_60']['xy_mae_mm']} mm")
    if isinstance(llm_res, dict) and "overall_85_exact" in llm_res:
        print(f"LLM   : overall={llm_res['overall_85_exact']} ({llm_res['overall_85_accuracy']:.1%}), "
              f"T1-4 LLM={llm_res['tiers_1_to_4_comparison']['gemma3_4b_plus_guardrails']} vs "
              f"rules_parser={llm_res['tiers_1_to_4_comparison']['deterministic_rules_parser']}, "
              f"warm p50={llm_res['warm_latency']['p50_s']}s")


if __name__ == "__main__":
    main()
