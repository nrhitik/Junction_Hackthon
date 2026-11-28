# Humanoid Perception & Local LLM Instruction Grounding (`aaltonomous.brain`)

**2nd Place — Aalto University Humanoid Robot Challenge, Junction 2026 Hackathon**

This repository contains the **`aaltonomous/brain/`** perception and local language-grounding stack built for a **Unitree G1** humanoid robot sorting tabletop objects (`cube`, `cylinder`, `prism`) into bins (`left`, `center`, `right`), including bins fitted with shape-sorter cutout lids.

> **Scope & team split:** In our four-person Junction 2026 team, this repository covers the **local LLM instruction parser, camera-scene verification & human clarification loop, tabletop colour/instance segmentation, synthetic-to-real 3D shape classifier (`shapes.onnx`), and shape-sorter lid/hole localization**. Simulation and motion/control integration were developed by teammates on top of the organisers' starter interface (`aaltonomous/organisers/`), validated in simulation, and deployed on the physical Unitree G1 at the venue.

---

## Architecture

```
human instruction (free text)                    Unitree G1 head camera (RGB / optional depth)
             │                                                        │
             ▼                                                        ▼
  1. Local LLM (gemma3:4b via Ollama)               2. Tabletop segmentation (colors.py)
     JSON-schema rules: (colour, shape) -> bin         CIELAB table adaptation + HSV hues +
             │                                         convexity filter + k-means blob splitting
             │                                                        │
             └──────────────► 3. World & scene check ◄────────────────┘
                              (instruction.py + match.py)
                              - blocks unknown colours / shapes / bins & contradictions
                              - cross-checks rules against colours actually seen on table
                                (e.g. "red" blocks reading as "orange" under venue lights)
                              - holds ambiguous objects on table & asks 1 short question
                                                        │
                                                        ▼
                                        4. 3D shape & target drop pose
                                           - shapes.onnx (945 KB CNN via cv2.dnn, trained
                                             purely on synthetic renders of the 3D STL models)
                                           - lid.py + drop.py: cutout hole shape, 3D pose & yaw
```

Full module-by-module notes and CLI usage are in [`aaltonomous/brain/README.md`](aaltonomous/brain/README.md).

| Module | Purpose |
|---|---|
| [`aaltonomous/brain/llm.py`](aaltonomous/brain/llm.py) | Minimal standard-library Ollama client (`temperature = 0`, JSON schema enforcement) |
| [`aaltonomous/brain/instruction.py`](aaltonomous/brain/instruction.py) | `understand()` & `robot_plan()`: rule normalisation, specificity precedence, contradiction/OOV blocking |
| [`aaltonomous/brain/match.py`](aaltonomous/brain/match.py) | Cross-checks parsed sorting rules against live camera colours; holds ambiguous objects until answered |
| [`aaltonomous/brain/colors.py`](aaltonomous/brain/colors.py) | Illumination-adaptive CIELAB/HSV tabletop segmentation and k-means splitting of touching objects |
| [`aaltonomous/brain/render.py`](aaltonomous/brain/render.py), [`shapes.py`](aaltonomous/brain/shapes.py) | Synthetic 3D STL training renderer & 945 KB `shapes.onnx` classifier (`cv2.dnn`, no PyTorch at runtime) |
| [`aaltonomous/brain/lid.py`](aaltonomous/brain/lid.py), [`drop.py`](aaltonomous/brain/drop.py) | Slant-rectified shape-sorter lid & cutout hole detector (`cube` / `cylinder` / `prism`) and 3D drop poses |
| [`aaltonomous/brain/track.py`](aaltonomous/brain/track.py), [`locate.py`](aaltonomous/brain/locate.py) | 30 Hz background object tracker (`Watcher`) and 3D pelvis-frame localization |

---

## Evaluation & Known Limitations

### 1. Local LLM instruction grounding & camera-scene verification (`gemma3:4b`)

Evaluated across **54 diverse instructions** (22 randomised templates, 12 natural paraphrases, 10 multi-clause nested colour+shape exception rules, and 10 contradictory/out-of-vocabulary prompts) plus **15 adversarial & camera-lighting mismatch scenarios**:

| Benchmark | Result | Notes |
|---|---|---|
| Overall exact task-plan accuracy ($N = 54$) | **48 / 54 (88.9 %)** | Strict exact match across all `(colour, shape) -> bin` pairs and issue flags (`3.7 ± 1.2 s` per call locally) |
| — Standard templates & paraphrases | 34 / 34 | Includes shade synonyms (*scarlet*, *cobalt*, *lemon*) and *"remaining bin"* deductions |
| — Contradictions & unknown words | 9 / 10 | Conflicted colours/bins are blocked rather than executed |
| — Multi-exception nested colour+shape rules | 5 / 10 | Main weakness of the 4B model: when 3+ overrides are stacked in one sentence, an exception can be dropped |
| Camera-scene mismatch & OOV safety ($N = 15$) | **15 / 15** (vs. **1 / 15** raw JSON) | Holds objects and asks *"Should I treat orange as red?"* when venue lighting shifts hues; leaves uninstructed colours on the table |

### 2. Tabletop colour & instance segmentation (`colors.py`)

| Benchmark | Naive HSV baseline | `colors.find_objects` |
|---|---|---|
| Exact object set on 36 real frames (35 Unitree G1 head-camera frames across 20 episodes + 1 phone photo = 219 objects) | 2 / 36 frames (168/219 recall, 31 false positives) | **36 / 36 frames** (219/219 objects, 0 false positives) |
| Separating touching same-colour object pairs (20 synthetic contact scenes) | 0 / 20 | **20 / 20** (convexity check + pixel k-means split) |
| Full-episode video stability (`cam_high.mp4`, 391 sampled frames) | — | **0.26 % (1 / 391 frames)** spurious colour rate at **25.3 FPS (`39.6 ms/frame`)** on CPU |

**Limitations:** Under the venue lights, the robot's silver arm reads as `cyan` (ignored by default), and without depth `black`/`white` detection (`achromatic=True`) can pick up the robot's black hands. Object area bounds assume a table-level view rather than extreme close-ups.

### 3. Zero-shot sim-to-real 3D shape classification (`shapes.onnx`) & lid segmentation (`lid.py`)

`shapes.onnx` (945 KB) was trained **only on synthetic renders** of the organisers' STL meshes (`object_cube.stl`, `object_cylinder.stl`, `object_triangle.stl`) with random pose, lighting, table patches, and shuffled colour channels so the network learns geometry rather than colour:

| Metric | Score | Notes |
|---|---|---|
| Unseen real object crops (`testdata/shapes.json`, $N = 79$) | **97.5 % accuracy (77 / 79)** · **90.8 % Macro-F1** | Cubes: `37/38` (100 % precision); cylinders: `37/38` (100 % precision); prisms: `3/3` recall, `60 %` precision (only 3 real prism crops in `testdata/`, so prism precision is sensitive to the 2 errors) |
| CPU batch latency (9 objects via `cv2.dnn`) | **1.6 ms** | Runs with OpenCV alone on the robot (no PyTorch dependency) |
| Shape-sorter lid detection (`lid.py`) | **0 / 41** false positives on open-box robot frames | Finds all 3 cutout shapes (`cube`, `cylinder`, `prism`) on `3/3` top-down lid photos and detects the visible lid on `4/4` slanted frames (`~127 ms/frame`; front holes occluded by the box wall at steep slants are left as `None` rather than guessed) |

---

## Quickstart

```bash
# 1. Pull local model via Ollama
ollama pull gemma3:4b

# 2. Install minimal runtime dependencies (OpenCV, NumPy, SciPy, PyYAML)
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# 3. Run unit & live tests
.venv\Scripts\python -m unittest aaltonomous.brain.test_colors
.venv\Scripts\python -m unittest aaltonomous.brain.test_shapes
.venv\Scripts\python -m unittest aaltonomous.brain.test_lid
.venv\Scripts\python -m unittest aaltonomous.brain.test_instruction

# 4. Interactive terminal chat (supports `image <path>` to ground instructions against a camera frame)
.venv\Scripts\python -m aaltonomous.brain.chat
```

## License

MIT (see [`LICENSE`](LICENSE)). Organiser scene/calibration definitions in `aaltonomous/organisers/` belong to Aalto University (see [`aaltonomous/organisers/LICENSE`](aaltonomous/organisers/LICENSE)).
