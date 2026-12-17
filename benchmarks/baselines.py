"""Reference baselines for comparative evaluation against aaltonomous.brain.

1. `naive_hsv_detect`: standard fixed OpenCV HSV thresholding using HUES from `aaltonomous.brain.colors`
   with fixed S >= 70, V >= 70 gates (no CIELAB table adaptation, no shaded-face voting, no bin suppression,
   and no convexity/k-means contact splitting).
2. `parse_rules_baseline` & `baseline_bin_for`: deterministic regex instruction parser mirroring the team's
   `rules_parser.py` from `main-source-code`, paired with the same rule specificity precedence as `Plan.bin_for`.
"""
import re
import cv2
import numpy as np

from aaltonomous.brain.colors import HUES, Obj


def naive_hsv_detect(bgr, size=(0.004, 0.03), s_min=70, v_min=70):
    """Fixed HSV threshold + 5x5 morphological open + connected components in [lo, 3*hi]."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    valid = (s >= s_min) & (v >= v_min)
    lo, hi = (f * bgr.shape[0] * bgr.shape[1] for f in size)
    masks = {}
    for name, h0, h1 in HUES:
        masks[name] = masks.get(name, 0) | (valid & (h >= h0) & (h <= h1)).astype(np.uint8)
    objs = []
    kernel = np.ones((5, 5), np.uint8)
    for color, m in masks.items():
        if color == "cyan":
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        n, lab, st, cent = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            if lo <= area <= 3 * hi:
                x, y, w, h_box = (int(st[i, k]) for k in (
                    cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT
                ))
                objs.append(Obj(color, x, y, w, h_box, area, float(cent[i, 0]), float(cent[i, 1])))
    return sorted(objs, key=lambda o: (o.cx, o.cy))


_COLOR_WORDS = {
    "orange": "orange", "yellow": "yellow", "purple": "purple", "violet": "purple",
    "red": "red", "blue": "blue", "green": "green", "pink": "pink", "black": "black", "white": "white",
}
_SHAPE_WORDS = {
    "cube": "cube", "cubes": "cube", "square": "cube", "squares": "cube", "block": "cube", "blocks": "cube",
    "box": None, "cylinder": "cylinder", "cylinders": "cylinder", "round": "cylinder", "circle": "cylinder",
    "circles": "cylinder", "circular": "cylinder", "prism": "prism", "prisms": "prism",
    "triangle": "prism", "triangles": "prism", "triangular": "prism", "wedge": "prism", "wedges": "prism",
}
_BIN_WORDS = {"left": "left", "center": "center", "centre": "center", "middle": "center", "right": "right"}
_REST = (
    r"\b(everything else|anything else|the rest|all (?:the )?other(?: objects| ones| pieces)?|"
    r"other objects|remaining(?: objects| ones)?|all remaining)\b"
)
_LEAVE = (
    r"\b(leave|don'?t (?:move|touch|sort|pick)|do not (?:move|touch|sort|pick)|"
    r"ignore|keep .* on the table|stays? on the table|should stay)\b"
)


def _clause_items(clause):
    toks = re.findall(r"[a-z']+", clause)
    cols = [_COLOR_WORDS[w] for w in toks if w in _COLOR_WORDS]
    shps = [_SHAPE_WORDS[w] for w in toks if _SHAPE_WORDS.get(w)]
    bins = [_BIN_WORDS[w] for w in toks if w in _BIN_WORDS]
    return cols, shps, bins


def parse_rules_baseline(text):
    """Deterministic regex instruction parser -> list of (color|None, shape|None, bin|None), or None if unsafe."""
    t = " " + text.lower().replace("’", "'") + " "
    t = re.sub(r"\bbox(es)?\b", "bin", t)
    if not t.strip():
        return None
    rules = []
    if "respectively" in t:
        cols, shps, bins = _clause_items(t)
        keys = [(c, None) for c in cols] if cols else [(None, s) for s in shps]
        if keys and len(keys) == len(bins):
            return [(c, s, b) for (c, s), b in zip(keys, bins)]
        return None
    m = re.search(
        r"\b(?:everything|all(?: the)?(?: objects)?|all of them)\s+(?:but|except)(?: for)?\s+(.*?)\s+"
        r"(?:in|into|to|goes? (?:in|into|to))\s+the\s+(left|center|centre|middle|right)\b",
        t,
    )
    if m:
        cols, shps, _ = _clause_items(m.group(1))
        rules.append((None, None, _BIN_WORDS[m.group(2)]))
        rules += [(c, None, None) for c in cols] + [(None, s, None) for s in shps]
        t = t.replace(m.group(0), " ")
    for clause in re.split(r"[.;,:!?]|\band\b|\bthen\b|\bwhile\b|\bwhereas\b", t):
        if not clause.strip():
            continue
        cols, shps, bins = _clause_items(clause)
        if re.search(_REST, clause):
            if len(bins) == 1:
                rules.append((None, None, bins[0]))
                continue
            if re.search(_LEAVE, clause) and not bins:
                rules.append((None, None, None))
                continue
            return None
        if re.search(_LEAVE, clause) and not bins:
            if cols or shps:
                rules += [(c, shps[0] if len(shps) == 1 else None, None) for c in cols] or [
                    (None, s, None) for s in shps
                ]
            continue
        if not cols and not shps:
            if bins:
                return None
            continue
        if len(bins) != 1 or len(cols) > 1 or len(set(shps)) > 1:
            return None
        rules.append((cols[0] if cols else None, shps[0] if shps else None, bins[0]))
    if not rules:
        return None
    seen = {}
    for c, s, b in rules:
        if seen.setdefault((c, s), b) != b:
            return None
    return rules


def baseline_bin_for(rules, color, shape=None):
    """Resolve target bin from parsed regex rules using specificity precedence."""
    if not rules:
        return None
    for key in ((color, shape), (None, shape), (color, None), (None, None)):
        hits = [b for c, s, b in rules if (c, s) == key]
        if hits:
            return hits[-1]
    return None
