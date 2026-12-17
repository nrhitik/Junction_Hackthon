"""Live evaluation of local LLM instruction grounding (`gemma3:4b` via Ollama),
deterministic guardrails (`instruction.py` + `match.py`), and `parse_rules_baseline`.

Evaluates across 85 diverse cases in 5 tiers (`benchmarks/llm_cases.json`):
1. Standard organiser templates (N=24)
2. Natural paraphrases, shade synonyms & implicit deductions (N=16)
3. Shape-conditioned, negation/exclusion & stacked multi-exception rules (N=16)
4. Contradictions, ambiguity & OOV safety (N=14)
5. Camera-scene grounding & multi-turn clarification (N=15), including:
   - Raw LLM JSON ablation (no Python validation/scene-check)
   - Interactive 2-turn human clarification
   - Headless autonomous `robot_plan(..., wait=0.05)` Rung-2 scoring audit
"""
import json
import os
import time
from unittest import mock

import numpy as np

from aaltonomous.brain import instruction as ins
from aaltonomous.brain import llm
from aaltonomous.brain.instruction import SHAPES, SYSTEM, SCHEMA, understand, robot_plan
from aaltonomous.brain.match import PALETTE
from aaltonomous.organisers.tasks import BINS, COLORS
from benchmarks.baselines import baseline_bin_for, parse_rules_baseline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES_PATH = os.path.join(ROOT, "benchmarks", "llm_cases.json")


def _check_grid(bin_lookup, expected_grid, colors_to_check):
    """Compare bin_lookup(color, shape) against expected_grid over (color x SHAPES)."""
    mismatches = []
    for c in colors_to_check:
        exp_c = expected_grid.get(c, {})
        for s in SHAPES:
            want = exp_c.get(s) if isinstance(exp_c, dict) else exp_c
            got = bin_lookup(c, s)
            if got != want:
                mismatches.append(f"{c} {s}: got {got!r}, want {want!r}")
    return len(mismatches) == 0, mismatches


def _raw_llm_bin_for(raw_reply, color, shape):
    """Ablation: evaluate raw LLM JSON rules directly without Python normalization/validation."""
    rules = [(r.get("color"), r.get("shape"), r.get("bin")) for r in (raw_reply.get("rules") or [])]
    for key in ((color, shape), (None, shape), (color, None), (None, None)):
        hits = [b for c, s, b in rules if (c, s) == key]
        if hits:
            return hits[-1]
    return None


def _latency_summary(times_s):
    if not times_s:
        return {}
    arr = np.array(times_s, dtype=float)
    return {
        "n_calls": len(arr),
        "mean_s": round(float(arr.mean()), 3),
        "std_s": round(float(arr.std()), 3),
        "p50_s": round(float(np.percentile(arr, 50)), 3),
        "p95_s": round(float(np.percentile(arr, 95)), 3),
        "max_s": round(float(arr.max()), 3),
    }


def _rung2_points(got_bin, want_bin):
    """Organisers' Rung 2 scoring: +2 correct bin, -1 wrong bin, 0 left on table."""
    if got_bin is None:
        return 0
    return 2 if got_bin == want_bin else -1


def run():
    data = json.load(open(CASES_PATH, encoding="utf-8"))

    # Cold-load warmup call so model VRAM load time is separated from warm inference latency
    t_warm = time.perf_counter()
    llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": data["tier1_templates"][0]["text"]}], SCHEMA)
    cold_start_s = round(time.perf_counter() - t_warm, 3)

    warm_times = []
    tier_results = {}

    # Tiers 1-4: Single-turn instruction grounding vs. deterministic regex parser
    for tier_key in ("tier1_templates", "tier2_paraphrases", "tier3_shapes_negations_stacked", "tier4_contradictions_oov"):
        cases = data[tier_key]
        llm_exact = base_exact = issue_ok = safe_block_total = safe_block_ok = 0
        valid_total = valid_ok = retry_suspect = substring_around_hit = 0
        subtier_stats = {}
        failures = []

        for case in cases:
            text = case["text"]
            colors_eval = case.get("eval_colors", list(COLORS))
            exp_grid = case["expected"]
            exp_issues = case["expect_issues"]
            sub = case.get("subtype", tier_key)
            subtier_stats.setdefault(sub, {"n": 0, "llm_ok": 0, "baseline_ok": 0})
            subtier_stats[sub]["n"] += 1

            t0 = time.perf_counter()
            plan = understand(text)
            dt = time.perf_counter() - t0
            warm_times.append(dt)
            if dt > 5.0 and case.get("expect_negation_retry"):
                retry_suspect += 1

            grid_ok, errs = _check_grid(plan.bin_for, exp_grid, colors_eval)
            flags_ok = (bool(plan.issues) == exp_issues)
            if flags_ok:
                issue_ok += 1
            if grid_ok and flags_ok:
                llm_exact += 1
                subtier_stats[sub]["llm_ok"] += 1
            else:
                failures.append({"id": case["id"], "subtype": sub, "text": text,
                                 "errs": errs[:4], "issues": plan.issues, "dt_s": round(dt, 2)})

            if case.get("probe_around_substring"):
                # Check whether "around" triggered cylinder rule in plan.rules
                if any(s == "cylinder" for _, s, _ in plan.rules):
                    substring_around_hit += 1

            # Safety / preservation breakdown on Tier 4
            for c in colors_eval:
                for s in SHAPES:
                    want = exp_grid[c][s] if isinstance(exp_grid.get(c), dict) else exp_grid.get(c)
                    got = plan.bin_for(c, s)
                    if want is None:
                        safe_block_total += 1
                        if got is None:
                            safe_block_ok += 1
                    else:
                        valid_total += 1
                        if got == want:
                            valid_ok += 1

            # Baseline regex parser comparison
            b_rules = parse_rules_baseline(text)
            b_grid_ok, _ = _check_grid(lambda c, s: baseline_bin_for(b_rules, c, s), exp_grid, colors_eval)
            # For baseline: safe on Tier 4 if it returns None when issues expected & all expected are None,
            # or matches expected grid directly
            if exp_issues:
                b_ok = b_grid_ok and (b_rules is None or all(b in BINS for _, _, b in b_rules if b is not None))
            else:
                b_ok = b_grid_ok
            if b_ok:
                base_exact += 1
                subtier_stats[sub]["baseline_ok"] += 1

        tier_results[tier_key] = {
            "n": len(cases),
            "llm_exact": llm_exact,
            "llm_accuracy": round(llm_exact / len(cases), 4),
            "baseline_exact": base_exact,
            "baseline_accuracy": round(base_exact / len(cases), 4),
            "issue_flag_match": f"{issue_ok}/{len(cases)}",
            "unsafe_target_block_rate": round(safe_block_ok / safe_block_total, 4) if safe_block_total else None,
            "valid_clause_preservation_rate": round(valid_ok / valid_total, 4) if valid_total else None,
            "subtypes": subtier_stats,
            "sample_failures": failures[:8],
            **({"substring_around_cylinder_bug_triggered": bool(substring_around_hit)}
               if any(c.get("probe_around_substring") for c in cases) else {}),
            **({"slow_retry_suspected_on_negation": retry_suspect}
               if any(c.get("expect_negation_retry") for c in cases) else {}),
        }

    # Tier 5: Camera-scene grounding & multi-turn clarification (N=15)
    t5_cases = data["tier5_scene_grounding"]
    t5_raw_ok = t5_turn1_ok = t5_turn2_ok = t5_no_loop = 0
    auto_pts = auto_max_pts = auto_wrong_bins = auto_held_misses = 0
    t5_failures = []

    for case in t5_cases:
        seen = set(case["seen"])
        text = case["text"]
        # 1. Raw LLM JSON ablation (without Python instruction.py / match.py checks)
        raw_reply = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], SCHEMA)
        raw_ok, _ = _check_grid(lambda c, s: _raw_llm_bin_for(raw_reply, c, s), case["turn2_expected"], seen)
        if raw_ok:
            t5_raw_ok += 1

        # 2. Turn 1 (instruction.understand with seen)
        t0 = time.perf_counter()
        p1 = understand(text, seen=seen)
        warm_times.append(time.perf_counter() - t0)
        t1_ok, errs1 = _check_grid(p1.bin_for, case["turn1_expected"], seen)
        q_ok = bool(p1.question) == case["expect_question"]
        if t1_ok and q_ok:
            t5_turn1_ok += 1

        # 3. Turn 2 (reply if question expected)
        if case.get("reply") is not None:
            t0 = time.perf_counter()
            p2 = understand(case["reply"], p1.messages, seen=seen)
            warm_times.append(time.perf_counter() - t0)
            t2_ok, errs2 = _check_grid(p2.bin_for, case["turn2_expected"], seen)
            no_loop = p2.question is None
            if t2_ok:
                t5_turn2_ok += 1
            if no_loop:
                t5_no_loop += 1
            if not (t1_ok and q_ok and t2_ok and no_loop):
                t5_failures.append({"id": case["id"], "errs1": errs1, "errs2": errs2,
                                    "q1": p1.question, "q2": p2.question})
        else:
            if t1_ok:
                t5_turn2_ok += 1
            t5_no_loop += 1
            if not (t1_ok and q_ok):
                t5_failures.append({"id": case["id"], "errs1": errs1, "q1": p1.question})

        # 4. Headless autonomous robot_plan(wait=0.05) audit
        if "autonomous_true_mapping" in case:
            with mock.patch.object(ins, "ask", return_value=None):
                ap = robot_plan(text, seen=seen, log=lambda *_: None, wait=0.05)
            for c, want_b in case["autonomous_true_mapping"].items():
                got_b = ap.bin_for(c)
                auto_pts += _rung2_points(got_b, want_b)
                auto_max_pts += 2 if want_b is not None else 0
                if got_b is not None and got_b != want_b:
                    auto_wrong_bins += 1
                if got_b is None and want_b is not None:
                    auto_held_misses += 1

    tier_results["tier5_scene_grounding"] = {
        "n": len(t5_cases),
        "raw_llm_json_accuracy": round(t5_raw_ok / len(t5_cases), 4),
        "raw_llm_json_exact": f"{t5_raw_ok}/{len(t5_cases)}",
        "turn1_hold_and_question_accuracy": round(t5_turn1_ok / len(t5_cases), 4),
        "turn1_exact": f"{t5_turn1_ok}/{len(t5_cases)}",
        "interactive_turn2_accuracy": round(t5_turn2_ok / len(t5_cases), 4),
        "interactive_turn2_exact": f"{t5_turn2_ok}/{len(t5_cases)}",
        "no_question_loop": f"{t5_no_loop}/{len(t5_cases)}",
        "headless_autonomous_audit": {
            "rung2_points_scored": auto_pts,
            "rung2_max_possible_points": auto_max_pts,
            "rung2_score_fraction": round(auto_pts / auto_max_pts, 4) if auto_max_pts else None,
            "wrong_bin_drops": auto_wrong_bins,
            "unanswered_hold_misses": auto_held_misses,
        },
        "sample_failures": t5_failures[:8],
    }

    # Overall summary across all 85 cases (Tiers 1-4 exact + Tier 5 interactive turn 2)
    total_n = sum(tier_results[k]["n"] for k in ("tier1_templates", "tier2_paraphrases",
                                                 "tier3_shapes_negations_stacked", "tier4_contradictions_oov",
                                                 "tier5_scene_grounding"))
    total_llm_ok = (sum(tier_results[k]["llm_exact"] for k in ("tier1_templates", "tier2_paraphrases",
                                                                 "tier3_shapes_negations_stacked", "tier4_contradictions_oov"))
                    + t5_turn2_ok)
    t1_4_n = sum(tier_results[k]["n"] for k in ("tier1_templates", "tier2_paraphrases",
                                                "tier3_shapes_negations_stacked", "tier4_contradictions_oov"))
    t1_4_llm = sum(tier_results[k]["llm_exact"] for k in ("tier1_templates", "tier2_paraphrases",
                                                          "tier3_shapes_negations_stacked", "tier4_contradictions_oov"))
    t1_4_base = sum(tier_results[k]["baseline_exact"] for k in ("tier1_templates", "tier2_paraphrases",
                                                                "tier3_shapes_negations_stacked", "tier4_contradictions_oov"))

    return {
        "model": llm.MODEL,
        "overall_85_accuracy": round(total_llm_ok / total_n, 4),
        "overall_85_exact": f"{total_llm_ok}/{total_n}",
        "tiers_1_to_4_comparison": {
            "n": t1_4_n,
            "gemma3_4b_plus_guardrails": f"{t1_4_llm}/{t1_4_n} ({t1_4_llm / t1_4_n:.1%})",
            "deterministic_rules_parser": f"{t1_4_base}/{t1_4_n} ({t1_4_base / t1_4_n:.1%})",
        },
        "cold_start_s": cold_start_s,
        "warm_latency": _latency_summary(warm_times),
        "tiers": tier_results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
