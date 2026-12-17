# Aaltonomous Humanoid — Perception, Local LLM Grounding & Classical Robot Policy

**2nd Place — Aalto University Humanoid Robot Challenge, Junction 2026 Hackathon**

This repository (`main`) unifies the entire **team whynot** codebase for the **Unitree G1 + Dex3** humanoid sorting challenge (`cube`, `cylinder`, `prism` into `left`, `center`, `right` bins, including shape-sorter cutout lids): both the **`aaltonomous/brain/`** perception and local LLM instruction-grounding stack (with reproducible [`benchmarks/`](benchmarks/)) and the full CPU-only Docker submission policy (**`aaltonomous/baselines/classical/`**, `docker.io/priyamb/aaltonomous-policy:v3`, digest `sha256:f4e9f112325342e5a865a28194d0a02290bb0a18de7a8c0406591dc80c4f60bb`).

> **Real-robot finals result & why `v3` dropped the in-container LLM:**
> - **Live Unitree G1 execution under shifted geometry:** `aaltonomous-policy:v3` ran **live on the physical Unitree G1 humanoid at the Junction 2026 finals**, picking up tabletop objects and placing them into the target boxes **even when physical table and box measurements changed during the run**. Rather than trusting static coordinates, `perception.py` re-measures the bin row's front edge from head RGB-D depth at the start of each episode, fuses `colors.find_objects`, `shapes.onnx`, and `lid.find_lid` with 3D depth geometry, compensates for measured real-robot arm sag, and verifies picks/places via head-camera + finger-contact feedback (`policy.py`).
> - **`sim v1` (LLM) → `v3` (`rules_parser.py`) trade-off:** Within our four-person team, **`aaltonomous/brain/`** built the local LLM (`gemma3:4b`) instruction parser, camera-scene verification/clarification loop, tabletop segmentation, `shapes.onnx`, and lid detector. In early `v1` container tests with the LLM bundled inside Docker, the image ballooned to **`~3–4 GB`** and multi-second LLM inference delayed execution long enough that the robot sat idle/stalled instead of acting. For `v2`/`v3`, we replaced in-container LLM calls with a zero-latency deterministic parser (`rules_parser.py`, `< 1 ms`), shrinking the submission image to **`~1.5 GB` (CPU-only)** while keeping the full `aaltonomous/brain/` local-LLM + camera-grounding stack in the repo for interactive use and evaluation.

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

| Path | Purpose |
|---|---|
| [`aaltonomous/brain/llm.py`](aaltonomous/brain/llm.py) | Minimal standard-library Ollama client (`temperature = 0`, JSON schema enforcement) |
| [`aaltonomous/brain/instruction.py`](aaltonomous/brain/instruction.py) | `understand()` & `robot_plan()`: rule normalisation, specificity precedence, contradiction/OOV blocking |
| [`aaltonomous/brain/match.py`](aaltonomous/brain/match.py) | Cross-checks parsed sorting rules against live camera colours; holds ambiguous objects until answered |
| [`aaltonomous/brain/colors.py`](aaltonomous/brain/colors.py) | Illumination-adaptive CIELAB/HSV tabletop segmentation and k-means splitting of touching objects |
| [`aaltonomous/brain/render.py`](aaltonomous/brain/render.py), [`shapes.py`](aaltonomous/brain/shapes.py) | Synthetic 3D STL training renderer & 945 KB `shapes.onnx` classifier (`cv2.dnn`, no PyTorch at runtime) |
| [`aaltonomous/brain/lid.py`](aaltonomous/brain/lid.py), [`drop.py`](aaltonomous/brain/drop.py) | Slant-rectified shape-sorter lid & cutout hole detector (`cube` / `cylinder` / `prism`) and 3D drop poses |
| [`aaltonomous/brain/track.py`](aaltonomous/brain/track.py), [`locate.py`](aaltonomous/brain/locate.py) | Background object tracker (`Watcher`) and 3D pelvis-frame localization |
| [`aaltonomous/baselines/classical/`](aaltonomous/baselines/classical/) | Full submission policy: RGB-D perception fusion, Pinocchio IK planner & kinematics, URDF self-collision `team_safety.py`, `rules_parser.py`, `policy_server.py` |
| [`aaltonomous/interface/`](aaltonomous/interface/), [`scene/`](aaltonomous/scene/), [`deploy/`](aaltonomous/deploy/) | Frozen `AaltoEnv` robot/sim interface, safety filter, scene geometry/scoring, and WebSocket replay/eval harness |
| [`docker/team.Dockerfile`](docker/team.Dockerfile) & [`tools/`](tools/) | Submission container build (`aaltonomous-policy:v3`; requires external `third_party/xr_teleoperate/assets/g1/` URDF + meshes in build context) and sim/real diagnostic & IL scripts (`task2_live.py`, etc.) |
| [`benchmarks/`](benchmarks/) | Reproducible evaluation scripts ([`run_all.py`](benchmarks/run_all.py)), baselines, verified GT ([`ground_truth.json`](benchmarks/ground_truth.json), [`llm_cases.json`](benchmarks/llm_cases.json)), and [`results.json`](benchmarks/results.json) |

---

## Verified Evaluation & Known Limitations

All metrics below are generated directly from [`benchmarks/results.json`](benchmarks/results.json) via `python -m benchmarks.run_all`.

### 1. Tabletop Colour & Instance Segmentation (`colors.py` vs. `naive_hsv_detect`)

Evaluated with 1-to-1 Hungarian matching (`IoU >= 0.50` + exact camera-colour match) across dev frames (`testdata`), **unseen held-out video frames** (20 newly sampled frames in [`benchmarks/heldout_frames/`](benchmarks/heldout_frames/) + 6 `drop2_*.jpg` frames), out-of-distribution close-up phone photos ([`benchmarks/venue_media/`](benchmarks/venue_media/)), and 36 synthetic touching same-colour pairs:

| Split / Benchmark | `naive_hsv` F1 (Strict Frames) | `colors.find_objects` F1 (P / R) | Strict IoU+Colour Frames | Notes |
|---|---|---|---|---|
| `testdata` count-only check (36 frames, 219 objs) | `175/219` recall (`5/36`) | **`219/219` recall (`36/36`)** | `36/36` (count-only) | Dev frames used during heuristic tuning; count-only ignores box IoU |
| Dev boxes (`dev_testdata_boxes`, 13 frames, 81 objs) | `0.658` (`1/13`) | **`1.000`** (`1.000` / `1.000`) | **`13/13`** (`mIoU 0.998`) | Includes 2 visible objects omitted from `shapes.json` |
| **Unseen Held-Out Clean** (10 frames, 50 objs) | `0.792` (`4/10`) | **`0.990`** (`0.980` / `1.000`) | **`9/10`** (`mIoU 0.966`) | Unseen `drop2` & `g1_pick_cube` frames with minimal occlusion |
| **Unseen Held-Out Hard** (16 frames, 74 objs) | `0.742` (`4/16`) | **`0.893`** (`0.882` / `0.905`) | **`9/16`** (`mIoU 0.961`) | Arm/hand occlusions and bin walls cut by arm (`9` FPs, `7` FNs) |
| **Unseen Held-Out Combined** (26 frames, 124 objs) | `0.762` (`8/26`) | **`0.932`** (`0.921` / `0.944`) | **`18/26`** (`mIoU 0.964`) | Drops to **`0.566` F1** vs. physical colour (`red` reads as `orange`) |
| Touching same-colour pairs (36 rendered pairs) | `0.390` (`2/36`) | **`0.933`** (`1.000` / `0.875`) | **`27/36`** (`mIoU 0.890`) | Convexity + pixel k-means split on verified empty table canvases |
| OOD close-up phone photos ([`benchmarks/venue_media/`](benchmarks/venue_media/), 13 imgs) | `0.000` (`0/13`) | **`0.000`** (`0.000` / `0.000`) | `0/13` (`8` FPs) | Single close-up objects exceed `size=(0.004, 0.03)` table-view bounds |
| Full-video spurious-colour rate & CPU speed | — | **`0.26%`** (`cam_high`, `1/391`) · **`2.06%`** (`drop2`, `10/485`) | **`24.2 FPS`** (`41.3 ms` mean, `48.1 ms` p95) | Measured over 876 sampled frames across both MP4 datasets |

**Measured limitations (`colors.py`):**
- **No chromatic white-balance normalization:** Foreground subtraction adapts to the table's CIELAB `(a, b)` colour, but colour naming uses fixed HSV thresholds (`HUES`), causing physical `red` blocks to classify as `orange` under warm venue lights (`0.566` physical-colour F1 on `heldout_all`) and sensitivity to strong lighting shifts (`F1 = 0.531` at `Δa,Δb = -10`; `0.436` at `1.5×` brightness).
- **Horizontal bin-row dead-zone:** `any(y0 <= cy <= y1 for y0, y1 in rows)` in `colors.py` suppresses objects sharing image rows with a bin of the *same* colour mask anywhere across the image width—verified by dropping a `red` (`H=4`) object outside the bins at **`15/24` tested y-positions** (`y = 60..270`), vs. `1/24` (`orange`) and `0/24` (`yellow`).
- **Arm/hand artifacts:** Silver arms read as `cyan` (ignored by default) and `achromatic=True` picks up black Dex3 hands without depth masking.

---

### 2. Zero-Shot Sim-to-Real 3D Shape Classifier (`shapes.onnx`), Lid (`lid.py`), & Tracker (`track.py`)

`shapes.onnx` (945 KB, `cv2.dnn` CPU latency: **`0.56 ms`** batch=1, **`1.59 ms`** batch=6, **`2.20 ms`** batch=9) was trained **solely on synthetic STL renders** with RGB channel shuffling:

| Benchmark Split | Oracle GT Acc / Macro-F1 | `prism` Recall / Prec | ECE (10 bins) | End-to-End `(Color+Shape)` F1 |
|---|---|---|---|---|
| `testdata/shapes.json` (`N=79`, `3` phone prisms) | **97.5%** (`77/79`) / **0.908** | `100%` (`3/3`) / `60.0%` | `0.113` | **0.963** |
| Dev full boxes (`N=81`, `3` phone prisms) | **95.1%** (`77/81`) / **0.849** | `100%` (`3/3`) / `60.0%` | `0.130` | **0.951** |
| **Unseen Held-Out Clean** (`N=50`, `6` G1 prisms) | **86.0%** / **0.831** | `100%` (`6/6`) / `54.5%` | `0.088` | **0.832** |
| **Unseen Held-Out Hard** (`N=74`, `10` G1 prisms) | **64.9%** / **0.656** | `100%` (`10/10`) / `30.3%` | `0.161` | **0.627** |
| **Unseen Held-Out Combined** (`N=124`, `16` G1 prisms) | **73.4%** / **0.721** | `100%` (`16/16`) / `36.4%` | `0.098` | **0.717** |
| OOD close-up phone photos (`N=13`, incl. black cubes) | **76.9%** / **0.778** | `100%` (`3/3`) / `50.0%` | `0.282` | `0.000` (detector scale miss) |
| Post-split touching pairs (`36` contact scenes) | **91.7%** (`72` isolated) | `95.8%` / `92.0%` | — | **87.3%** acc after k-means split |

**Key shape finding:** On real Unitree G1 frames (`heldout_all`), `shapes.onnx` keeps **`100%` (16/16) prism recall** and **`88.9%` cylinder F1**, but **misclassifies `25/72` cubes as prisms** (`cube` recall drops to `46.5%` on occluded `heldout_hard` frames)—which is exactly why the team's final submission (`main-source-code`) fused `shapes.onnx` with 3D depth top-face geometry (`cube` tie-breaker).

**Lid (`lid.py`) & Tracker (`track.py`) results:**
- **Open-box specificity:** **`1/63` false positive** (`0/41` on `testdata`, `1/20` on `heldout_frames`: `drop2_h_07100.jpg`, `0/2` unseen open boxes).
- **Real lid photos & slanted videos:** `7/7` exact on `testdata/lid_*.jpg`; `1/3` exact on unseen [`benchmarks/venue_media/`](benchmarks/venue_media/) stills (`lid_01.jpg` missed box ID, `lid_02.jpg` misclassified slanted `prism` hole as `cube`); **`46/46` (`100%`)** sampled frames across all 3 real slanted videos (`box='left'`, `prism` hole).
- **3D metric pose (`60` synthetic scenes, `41.0 ms` mean):** `52/60` detected, **`6.1 mm` XY MAE** (`9.5 mm` p95), **`4.93 mm` Z MAE**, **`0.73°` yaw MAE**. Known bug: `filled` hole detection scores **`12/12`** when all 3 holes are visible but **`0/9` (`0%`)** when `< 3` holes are visible due to `len(holes) > 2` in `lid.py`.
- **`Watcher` & `Tracker`:** `feed()` takes **`4.4 µs` mean (`7.1 µs` p99)** with a **`24.5 Hz`** background loop; majority shape voting holds confirmed-track shape flip rates to `0.00%–0.96%` across 90-frame clips.

---

### 3. Local LLM Instruction Grounding (`gemma3:4b` vs. `rules_parser`)

Evaluated live across **85 cases in 5 tiers** ([`benchmarks/llm_cases.json`](benchmarks/llm_cases.json)) comparing `instruction.understand()` (`gemma3:4b` + Python world guardrails) against the team's deterministic regex baseline (`parse_rules_baseline`, mirroring `main-source-code`'s `rules_parser.py`):

| Tier | `gemma3:4b` + Guardrails | `rules_parser` Baseline | Key Observations |
|---|---|---|---|
| **Overall (`N = 85`, Tiers 1–4 + Interactive T5)** | **72 / 85 (84.7 %)** | — | Cold load `6.03 s`; warm latency **`2.99 s` p50** (`6.09 s` p95, `3.24 ± 1.51 s` mean) |
| **Tiers 1–4 Combined (`N = 70`)** | **57 / 70 (81.4 %)** | **47 / 70 (67.1 %)** | LLM +14.3 pp overall; wins on paraphrases & safety, loses on negation/stacked exceptions |
| — Tier 1: Standard templates (`N = 24`) | **24 / 24 (100 %)** | 24 / 24 (100 %) | Exact match across all 8 organiser templates |
| — Tier 2: Paraphrases, shades & implicit bins (`N = 16`) | **15 / 16 (93.8 %)** | 8 / 16 (50.0 %) | Handles *scarlet/cobalt/golden* & *"remaining bin"*; 1 failure swapped `"respectively"` |
| — Tier 3: Shapes, negations & stacked rules (`N = 16`) | 6 / 16 (37.5 %) | **11 / 16 (68.8 %)** | `5/6` 2-tier shapes, **`0/3` negations** (triggers slow `RETRY`), **`0/6` 3+ stacked overrides** |
| — Tier 4: Contradictions, OOV & vague prompts (`N = 14`) | **12 / 14 (85.7 %)** | 4 / 14 (28.6 %) | `14/14` issues flagged; **`84.2%` unsafe target block rate**, **`87.0%` valid-clause preservation** |
| **Tier 5: Camera-scene mismatch (`N = 15`)** | **15 / 15 (100 %)** (2-turn) | — | Raw LLM JSON ablation: **`7/15 (46.7 %)`** · Turn-1 hold+question: **`15/15 (100 %)`** (`14/15` no loop) |

**Autonomous deployment caveat (`robot_plan`):** In headless autonomous mode (`wait=0.05`, no human terminal answering `ask.py`), `plan.hold` achieves **`0` wrong-bin (`-1`) drops**, but leaves **5/5** hue-shifted (`"orange"`) objects unsorted on the table (**`38/48` = `79.2%` Rung-2 points**) because `ask()` times out without an auto-aliasing fallback.

---

## Setup & Running the Project

Choose the setup track matching what you want to run:

### Track A — Vision, Local LLM & Reproducible Benchmarks (`Windows / macOS / Linux`, CPU-only)

Runs `aaltonomous/brain/` (colour/instance detection, `shapes.onnx`, lid pose estimation, tracker, and local `gemma3:4b` instruction grounding) plus the full [`benchmarks/`](benchmarks/) suite out of the box.

```bash
# 1. Create a virtual environment & install core dependencies (NumPy, OpenCV, SciPy, PyYAML)
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\python -m pip install -r requirements.txt
# Linux / macOS:
# .venv/bin/python -m pip install -r requirements.txt

# 2. (Optional) Install Ollama and pull gemma3:4b for live LLM instruction parsing & chat
ollama pull gemma3:4b

# 3. Run unit tests (offline tests run without Ollama; live LLM tests auto-skip if Ollama is offline)
.venv\Scripts\python -m unittest aaltonomous.brain.test_colors aaltonomous.brain.test_shapes aaltonomous.brain.test_lid aaltonomous.brain.test_locate aaltonomous.brain.test_track aaltonomous.brain.test_drop aaltonomous.brain.test_instruction

# 4. Reproduce evaluation benchmarks -> benchmarks/results.json
.venv\Scripts\python -m benchmarks.run_all --skip-llm   # offline vision + lid + tracker only
.venv\Scripts\python -m benchmarks.run_all              # full suite including live 85-case LLM eval

# 5. Interactive terminal instruction chat (type `image <path>` to ground rules against a camera photo)
.venv\Scripts\python -m aaltonomous.brain.chat

# 6. (Optional) Re-render synthetic STL training data & retrain shapes.onnx (requires PyTorch)
.venv\Scripts\python -m pip install -r requirements-train.txt
.venv\Scripts\python -m aaltonomous.brain.shapes train
```

### Track B — Classical Robot Policy, IK Planner & Mock World (`Linux / WSL2 / Conda`, no Isaac Sim needed)

Runs the full `aaltonomous/baselines/classical/` state machine, Pinocchio FK/IK planner, URDF convex-hull self-collision checker (`team_safety.py`), rendered mock world, and WebSocket policy server locally without needing a physical G1 or Isaac Sim.

```bash
# 1. Create a Linux / WSL2 Python 3.10+ (or Conda) environment with Pinocchio & WebSocket deps
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt msgpack "websockets>=12" pin==3.3.1

# 2. Fetch the Unitree G1 URDF & collision meshes expected at third_party/xr_teleoperate/assets/g1/
git clone --depth 1 https://github.com/unitreerobotics/xr_teleoperate.git third_party/xr_teleoperate

# 3. Run the policy in the rendered offline mock world (or --dry-run for detections + IK plans only)
python -m aaltonomous.baselines.classical.run --backend mock --seed 3
python -m aaltonomous.baselines.classical.run --backend mock --dry-run
python -m unittest aaltonomous/baselines/classical/test_classical.py

# 4. Start the submission WebSocket policy server (:8000) & verify >= 27 Hz command-rate compliance
python -m aaltonomous.baselines.classical.policy_server &
python -m aaltonomous.deploy.replay --synthetic 100 --policy ws://localhost:8000
```

### Track C — Submission Docker Image & Isaac Sim Harness (`docker/team.Dockerfile`)

Builds or runs the competition submission container (`aaltonomous-policy:v3`, CPU-only, `~1.5 GB`). Note that [`docker/team.Dockerfile`](docker/team.Dockerfile) expects `aaltonomous/` and `third_party/xr_teleoperate/assets/g1/` staged inside an `app/` directory in the build context:

```bash
# 1. Stage the app/ build context (after cloning third_party/xr_teleoperate as in Track B Step 2)
mkdir -p app/third_party/xr_teleoperate/assets
cp -r aaltonomous app/
cp -r third_party/xr_teleoperate/assets/g1 app/third_party/xr_teleoperate/assets/

# 2. Build & run the CPU-only v3 submission container (or pull docker.io/priyamb/aaltonomous-policy:v3)
docker build -f docker/team.Dockerfile -t aaltonomous-policy:v3 .
docker run --rm -p 8000:8000 aaltonomous-policy:v3

# 3. Validate protocol & >= 27 Hz throughput without a simulator
python -m aaltonomous.deploy.replay --synthetic 100 --policy ws://localhost:8000

# 4. Full physics evaluation (requires Aalto University's challenge Isaac Sim container `aalto-sim:v1`)
python -m aaltonomous.sim.evaluate --policy ws://localhost:8000 --task sort_fixed --trials 2
```

## License

MIT (see [`LICENSE`](LICENSE)). Organiser scene/calibration definitions in `aaltonomous/organisers/` belong to Aalto University (see [`aaltonomous/organisers/LICENSE`](aaltonomous/organisers/LICENSE)).
