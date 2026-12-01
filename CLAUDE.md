# SoccerNet-GSR — Pipeline Reference

This file documents the two ways the SoccerNet Game-State-Reconstruction
(tracking + jersey number/color/team + court homography → JSON) pipeline gets
run in this repo:

1. **Via the API** (`jersey_model/api_finetune.py`) — a FastAPI service that
   downloads a video from MinIO and drives the whole pipeline automatically
   (`/start-pipeline`), or fine-tunes the jersey-CLIP head on a user's
   verified data before re-inferring (`/start-overfitting`).
2. **"Classic" manual inference** — the same underlying scripts invoked
   directly on a GPU cluster via Slurm `.sbatch` files, against whatever is
   already sitting in `data/<split>/<video_name>/img1/`.

A ready-to-copy bundle of every file needed to assemble a new `sbatch`
submission on another GPU cluster lives in [`cluster_launch_kit/`](cluster_launch_kit/)
(see the last section of this file).

---

## 1. Core concepts

- **Conda env**: `SoccernetGSR` (`conda activate SoccernetGSR`), used by every
  `.sbatch` script in this repo.
- **Project package**: this repo is installed editable (`pip install -e .`
  from [setup.py](setup.py)) because `inference_soccernetGSR.py` imports
  `yolox` (compiled C++/CUDA extensions built by `setup.py`), plus `sfr`,
  `reid`, `IDATR` as local packages.
- **Config file**: [configs/config.yaml](configs/config.yaml) — single source
  of truth for model checkpoints, device, and `DATA_DIR`/`DATA_SETS`. Both
  run modes load a (possibly patched) copy of this file.
- **Data layout** every script expects:
  ```
  <DATA_DIR>/<split>/<video_name>/img1/000001.jpg, 000002.jpg, ...
  ```
  where `<split>` is one of `DATA_SETS` (normally just `test`). Outputs
  (`.npy` keypoints, `interpolate_<video_name>.txt`, `<video_name>.json`,
  visualizations) are written next to `img1/` inside the same video folder.
- **Checkpoints** (under `checkpoints/`, referenced from `config.yaml`):
  - `yolox_soccernet.pth.tar` — YOLOX player/ball detector (`TRACKER.MODEL_PATH`)
  - `sports_model.pth.tar-60` — ReID feature extractor (`REID.MODEL_PATH` / `IDATR.MODEL_PATH`)
  - `SoccernetGSR_EfficientNet_Best.pth` — keypoint/homography model (`SFR.MODEL_PATH`, used by `kpts.py`)
  - `CLIP_Jersey.pth` — jersey number/color/role CLIP head (`CLIP.MODEL_PATH`, used when `JERSEY_MODE: CLIP`)
  - `lora_model_jersey_role_soccernet/` — LoRA jersey model (`LLAMA.MODEL_PATH`, used when `JERSEY_MODE: LLAMA`)
  - `ClipReid_B16.pth`, `osnet_x1_0_*.pth` — alternate ReID backbones

---

## 2. Pipeline A — via the API (`jersey_model/api_finetune.py`)

FastAPI app, run with `uvicorn`/`python jersey_model/api_finetune.py` (port
8000). Single-worker executor (`ThreadPoolExecutor(max_workers=1)`): only one
pipeline job runs at a time, others queue.

### Endpoints
- `POST /start-pipeline?video_name=...&user_id=...` → classic full pipeline
- `POST /start-overfitting?video_name=...&user_id=...` → per-user fine-tune + re-infer
- `GET /status/{job_id}`, `GET /result/{job_id}` (JSON), `GET /result-video/{job_id}` (MP4)
- `GET /jobs`, `GET /health`

### Config/env (defaults baked into the script, overridable by env vars)
| Var | Default | Purpose |
|---|---|---|
| `DATA_DIR` | `<project>/data` | working directory for videos/frames/outputs |
| `CONFIG_PATH` | `<project>/configs/config.yaml` | base config, copied+patched per job |
| `MINIO_ENDPOINT/ACCESS_KEY/SECRET_KEY/BUCKET/SECURE` | `uefa.mont.priv:9000` / `admin` / `password_uefa` / `videos` / `false` | video storage |
| `DB_HOST/PORT/NAME/USER/PASSWORD` | `uefa.mont.priv` / `5432` / `fatigue` / `admin` / `password123` | predictions DB (`database_manager.py`) |
| `FRAME_FPS` | `25` | ffmpeg extraction + output MP4 fps |

### `/start-pipeline` → `run_pipeline()` steps
1. **download_video** — pull `<video_name>.{mp4,mkv,avi,mov}` from MinIO bucket `videos` → `data/<video_name>.mp4`
2. **extract_frames** — `ffmpeg -vf fps=25` → `data/test/<video_name>/img1/%06d.jpg`
3. `build_temp_config()` — copy `config.yaml`, force `DATA_DIR`/`DATA_SETS=['test']`, dump to `data/config_<video_name>.yaml`
4. **kpts** — `python kpts.py --data-root data/test --video-name <video_name>` (keypoints/homography, EfficientNet)
5. **inference** — `python inference_soccernetGSR.py --config <tmp_config> --video-name <video_name>` (YOLOX detect + ByteTrack + ReID + jersey CLIP/LLAMA head → `interpolate_<video_name>.txt`)
6. **verify_jersey_qwen** — `python jersey_model/verify_jersey_qwen.py --config <tmp_config> --video-name <video_name>` (Qwen3-VL dichotomous re-check of jersey number/color per track, overwrites rows in `interpolate_<video_name>.txt` once 3 non-ambiguous votes agree)
7. **rmv_doub_bbox** — `python IDATR/rmv_doub_bbox.py --config <tmp_config> --video-name <video_name>`
8. **gen_tracklets** — `python IDATR/gen_tracklets.py ...` (ReID-based tracklet grouping)
9. **refine_tracklets** — `python IDATR/refine_tracklets.py ...` (DBSCAN merge/split)
10. **create_court_file** — `python IDATR/create_court_file.py ...` (pixel→pitch coordinate mapping)
11. **write_json** — `python write_json_file_team.py ...` → `data/test/<video_name>/<video_name>.json`
12. **visualize** — `python visualize_prediction_results.py ...` → overlay frames under `visualization/Predict_Visualization/`
13. **create_mp4_video** — mux `img1/` + overlay frames (overlay preferred, raw frame fallback) into `<video_name>_visualization.mp4` via ffmpeg/libx264
14. **upload_to_minio** — push MP4 as `<video_name>_inferred.mp4`
15. **save_predictions_to_db** — load the JSON, stamp `video_id=<video_name>_inferred`, insert via `DatabaseManager.process_json_data(data, user_id)`

Each step is run as a subprocess (`run_python_step`) with `cwd=PROJECT_DIR`
and `TORCH_FORCE_WEIGHTS_ONLY_LOAD=0`; last 10 stdout/stderr lines are
captured into the job log.

### `/start-overfitting` → `run_overfitting_pipeline()` steps
Fine-tunes the jersey CLIP head on **all** of a user's verified predictions
(across all their videos), then re-infers only the requested video:
1. `_ensure_frames()` — download+extract frames for the target video if not already on disk; run `kpts.py` if `.npy` not already computed
2. `DatabaseManager.get_verified_predictions_for_user(user_id)` — gather every verified prediction the user owns, across all their videos
3. For each source video referenced, `_ensure_frames()` its frames too, then build a JSON manifest `data/overfit_manifest_user<id>.json` = `[{"img_dir": ..., "predictions": [...]}, ...]`
4. **finetune_clip** — `python jersey_model/fineTune.py --video-name <base> --manifest <manifest> --output-path jersey_model/CLIP_finetunne_user<id>.pth` (loads base `CLIP_Jersey.pth`, freezes CLIP backbone + color head, trains only role/digit1/digit2 classifier heads, 16 epochs/batch 16/lr 1e-4 by default)
5. `build_temp_config(base_name, clip_weights_path=...)` — forces `JERSEY_MODE: CLIP` + `CLIP.MODEL_PATH=<new weights>`
6. **inference** — re-run `inference_soccernetGSR.py` with the new CLIP head
7. Qwen verification is **skipped by design** for this flow
8. Same downstream steps as the classic pipeline (`rmv_doub_bbox` → `gen_tracklets` → `refine_tracklets` → `create_court_file` → `write_json` → `visualize`)
9. MP4 built and uploaded as `<base>_overfit.mp4`; JSON persisted to DB as `<base>_overfit` (never overwrites the `_inferred` classic output)

### Running it
```bash
conda activate SoccernetGSR
python jersey_model/api_finetune.py          # listens on 0.0.0.0:8000
```
or via Docker (`Dockerfile.api`, NGC `pytorch:25.08-py3` base, DGX Spark/GB10
oriented — see [cluster_launch_kit/docker_reference/](cluster_launch_kit/docker_reference/)
for the exact pip/constraint workarounds baked into the image if you need to
reproduce the env by hand on a bare cluster node).

---

## 3. Pipeline B — classic manual inference (Slurm `sbatch`)

No API, no MinIO/DB — operates directly on whatever is already under
`data/<split>/<video_name>/img1/` per `configs/config.yaml` (`DATA_DIR`,
`DATA_SETS`). This is the mode used when running jobs by hand on the GPU
cluster.

### End-to-end: `pipeline.sbatch`
```bash
conda activate SoccernetGSR
python kpts.py
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0
python inference_soccernetGSR.py --config configs/config.yaml
./refine_tracklets.sh      # rmv_doub_bbox -> gen_tracklets -> refine_tracklets -> create_court_file
python write_json_file_team.py
python visualize_prediction_results.py
```
`#SBATCH --gres=gpu:1 --cpus-per-task=16 --mem=32G --time=14:00:00`.

Note: without `--video-name`, `kpts.py` and all the other scripts iterate
over **every** folder under `DATA_DIR/<split>/`, not just one video — unlike
the API flow, which always scopes to a single `--video-name`.

### `refine_tracklets.sh` (also runnable standalone via `refin_tracklets.sbatch`)
```bash
PYTHON_EXEC=/home/cgavage/anaconda3/envs/SoccernetGSR/bin/python
$PYTHON_EXEC IDATR/rmv_doub_bbox.py
$PYTHON_EXEC IDATR/gen_tracklets.py
$PYTHON_EXEC IDATR/refine_tracklets.py
$PYTHON_EXEC IDATR/create_court_file.py
```

### Standalone per-step sbatch scripts
| Script | Runs | Resources |
|---|---|---|
| `kpts.sbatch` | `python kpts.py` | gpu:2, 8 cpu, 32G, 14h |
| `inference.sbatch` | `python inference_soccernetGSR.py --config configs/config.yaml` | gpu:1, 8 cpu, 32G, 14h |
| `refin_tracklets.sbatch` | `./refine_tracklets.sh` | gpu:1, 8 cpu, 16G, 8h |
| `create_court.sbatch` | `./create_court.sh` (just `IDATR/create_court_file.py`) | gpu:1, 8 cpu, 16G, 14h |
| `wirte_json.sbatch` | `python write_json_file_team.py` | gpu:2, 8 cpu, 32G, 14h |
| `visualize.sbatch` | `python visualize_prediction_results.py` | gpu:2, 8 cpu, 32G, 14h |
| `estimation.sbatch` | `python write_json_file_team.py` (duplicate of wirte_json.sbatch, gpu:1/16G) | gpu:1, 8 cpu, 16G, 14h |
| `jersey_model/finetune.sbatch` | `python jersey_model/fineTune.py` (no CLI args → pulls predictions from `FINETUNE_API_BASE`/`--video-name` defaults, needs editing before use) | gpu:1, 8 cpu, 32G, 14h |

All per-step scripts accept `--config <path> --video-name <name>` on the
underlying python scripts even though the checked-in `.sbatch` files mostly
omit `--video-name` (full-dataset mode) — add it yourself to scope a run to
one video, matching what the API flow does internally.

### CLI reference for the core scripts
- `kpts.py --data-root data/ [--video-name NAME]` (no `--config`; checkpoints/template paths are hardcoded to `checkpoints/SoccernetGSR_EfficientNet_Best.pth`, `template/Pitch_Radar.png`, `template/soccernet_template_97.npy`)
- `inference_soccernetGSR.py --config configs/config.yaml [--video-name NAME]`
- `IDATR/rmv_doub_bbox.py / gen_tracklets.py / refine_tracklets.py / create_court_file.py --config ... [--video-name ...]`
- `write_json_file_team.py --config ... [--video-name ...]`
- `visualize_prediction_results.py --config ... [--video-name ...]`
- `jersey_model/verify_jersey_qwen.py --config ... --video-name NAME [--max-attempts 96] [--min-agreement 3] [--batch-size 4]` (not part of the classic `pipeline.sbatch`; only wired into the API flow, but can be run manually against an existing `interpolate_<video>.txt`)
- `jersey_model/fineTune.py --video-name NAME [--api-base URL | --manifest FILE] [--img-dir DIR] [--output-path PATH] [--base-weights PATH] [--epochs 16] [--batch-size 16] [--lr 1e-4]`

---

## 4. `cluster_launch_kit/` — bundle for a new GPU-cluster `sbatch`

Self-contained copy of every orchestration file (not the `yolox`/`reid`/`sfr`
library internals — those come from cloning/installing the full repo) needed
to assemble a fresh Slurm submission elsewhere. **Scope is intentionally
narrower than the root repo: this bundle is classic-inference-only — users
on this cluster run homography + detection + tracking + identification, not
fine-tuning.** Fine-tuning files (`jersey_model/fineTune.py`,
`sbatch/finetune.sbatch`, the `/start-overfitting` endpoint and
`run_overfitting_pipeline()`) have been removed from this bundle — they
still exist unmodified at the repo root (§2) if fine-tuning is ever needed
elsewhere.

```
cluster_launch_kit/
├── sbatch/                     Slurm job templates ONLY (no .sh here — see below)
│   ├── pipeline.sbatch          full chain (kpts -> inference -> refine -> json -> viz)
│   ├── kpts.sbatch / inference.sbatch / refin_tracklets.sbatch
│   └── create_court.sbatch / wirte_json.sbatch / visualize.sbatch / estimation.sbatch
├── refine_tracklets.sh          calls IDATR/*.py with bare `python` (conda env already
│                                active) -- lives at bundle root, NOT in sbatch/, because
│                                it uses paths like `IDATR/...` relative to the bundle root
├── create_court.sh              same reasoning, calls IDATR/create_court_file.py
├── kpts.py                      step 3 (keypoints/homography)
├── inference_soccernetGSR.py    step 4 (YOLOX + ByteTrack + ReID + jersey head, RTMPose-gated — see §5)
├── write_json_file_team.py      step 9 (final JSON)
├── visualize_prediction_results.py   step 10 (overlay viz) -- loads sfr/template/Radar.png
│                                at import time; crashes immediately if that file is missing
├── IDATR/
│   ├── rmv_doub_bbox.py / gen_tracklets.py / refine_tracklets.py / create_court_file.py
│   └── Tracklet.py              shared helper class (imported by gen/refine_tracklets)
├── jersey_model/
│   ├── api_finetune.py          the FastAPI orchestrator (Pipeline A), inference-only in this bundle:
│   │                            no /start-overfitting, verify_jersey_qwen step disabled, no DB write (see §5)
│   ├── CLIPFinetune.py          model class for the jersey/role/color head (inference only, no training loop here)
│   ├── verify_jersey_qwen.py / detectjersey_number.py   Qwen3-VL jersey verification — kept on disk, not called anymore, see §5
│   ├── types_config.py
│   └── requirement.txt          extra deps for the (now unused) Qwen side (transformers@git, qwen-vl-utils, accelerate)
├── pose_orientation.py          RTMPose back-facing gate for CLIP jersey IDs, see §5
├── configs/config.yaml          master config (edit DATA_DIR + checkpoint paths for the new cluster)
├── template/                    4 small template assets (<10KB total) kpts.py hardcodes
│                                as `template/Pitch_Radar.png` / `template/soccernet_template_97.npy`
├── sfr/template/                same 4 files, needed because create_court_file.py reads
│                                `SFR.TEMPLATE_PATH` ("sfr/template/Radar.png") from config.yaml
│                                and visualize_prediction_results.py hardcodes the same path
├── utils/sys_utils.py           `read_yaml_file`/`to_torch`/`normalize` used by IDATR/create_court_file.py and inference_soccernetGSR.py
├── logs/                        empty dir (.gitkeep) -- every .sbatch's --output=logs/... needs
│                                this to already exist, else the job fails to even start
├── setup.py                     builds the `yolox._C` CUDA/C++ extension — run `pip install -e .` from the real repo root, not from this bundle
├── requirements.txt             main project deps (+ rtmlib/onnxruntime-gpu for pose_orientation.py)
└── docker_reference/            Dockerfile.api / Dockerfile.inference / Dockerfile.api.backup
                                  — read-only reference for the exact pip/NGC-constraint
                                  workarounds (numpy<2, dill==0.3.8, opencv pin, torchreid
                                  --no-build-isolation, unsloth --no-deps, sitecustomize.py
                                  torch.load patch) if setting up the conda env by hand.
```

Every `.sbatch` file now starts with `cd "$SLURM_SUBMIT_DIR" || exit 1` right
after the `#SBATCH` directives, so the job's working directory is always the
bundle root regardless of Slurm site defaults — **submit from the bundle
root** (e.g. `cd cluster_launch_kit && sbatch sbatch/pipeline.sbatch`), not
from inside `sbatch/`, since `$SLURM_SUBMIT_DIR` is wherever `sbatch` itself
was invoked from, not the script's own directory.

**What this bundle is not**: it does not include the `yolox`/`reid`/`sfr`
*Python libraries* (model code, installed via `pip install -e .` from the
full repo) or `checkpoints/` (multi-GB weights) or `data/` — those must come from the full
repo clone / existing storage on the target cluster. It also does not include
any fine-tuning capability (see above) — this is purely the classic-inference
"which scripts get called in which order, with which flags/env vars, and
what resources each Slurm step needs" reference.

**To launch on a new cluster**: clone the full repo there, `pip install -e .`
from the real root, drop a `conda activate SoccernetGSR` env with
`requirements.txt` (+ `jersey_model/requirement.txt` if using Qwen
verification/fine-tuning) installed, point `configs/config.yaml`'s `DATA_DIR`
and `checkpoints/*` paths at the new filesystem, then adapt one of the
`.sbatch` templates in `cluster_launch_kit/sbatch/` (job name, `--output`
path, `--gres/--mem/--time`, and optionally add `--video-name` to scope a run
to a single video the way the API flow does).

---

## 5. Staged changes in `cluster_launch_kit/` (not applied to the root scripts yet)

The copies under `cluster_launch_kit/` have diverged from the production
root scripts described in §2/§3 — they're where the next iteration of the
jersey-ID step is being prototyped before it replaces the root files. If you
copy this bundle onto a new cluster, you get the new behaviour below; the
root repo still runs the old Qwen-based flow until these changes are ported
back.

### RTMPose back-facing gate (`pose_orientation.py`)
`inference_soccernetGSR.py` no longer calls jersey-CLIP on every frame of
every track. Instead, for each frame it runs RTMPose (top-down, via
`rtmlib` — onnxruntime backend, no mmcv/mmdet/mmpose compile needed) on the
existing YOLOX/Deep_EIoU boxes to flag which detections are **back-facing**
(jersey numbers are only legible from behind). YOLOX/Deep_EIoU keeps
detecting and tracking every player as before — RTMO was *not* used to
replace the detector; see the design discussion that preceded this change
for why (RTMPose top-down on known boxes is far cheaper than a one-stage
detector+pose model when a working detector already exists).

Heuristic — **geometric, not confidence-based**: COCO-17 keypoints 5/6
(left/right shoulder) and 11/12 (left/right hip) are anatomical labels, so
their on-screen left/right ordering flips between facing the camera
(`x[LEFT_SHOULDER] > x[RIGHT_SHOULDER]`) and back-facing
(`x[LEFT_SHOULDER] < x[RIGHT_SHOULDER]`), independently of either
keypoint's confidence. Each pair only votes once both its keypoints clear
`BACKFACING_GEOM_KEYPOINT_CONF_THRESH` (default `0.3`, env-overridable);
the shoulder and hip votes are combined into a confidence-weighted score
in `[-1, 1]` and thresholded at `BACKFACING_SCORE_THRESH` (default `0.0`).
An earlier version of this gate used keypoint-confidence alone (torso
confident + face not) — dropped because it was noisy in both directions
(ears often visible from behind; face keypoints often weak at 3/4 angles
that still face the camera). Tune the thresholds on real data before
trusting the gate.

**Debug sampling**: `inference_soccernetGSR.py` saves one annotated debug
crop every `ORIENTATION_DEBUG_SAMPLE_RATE` detections that go through the
gate (default `100`, env-overridable; `SAVE_ORIENTATION_DEBUG=0` disables
it) to `<DATA_DIR>/<split>/<video_name>/orientation_debug/`. Each crop is
padded with a black strip showing `frame`, `track_id`, `role`, the jersey
number actually written for that row, `color`, the back-facing score as a
`%` (or `N/A` when neither keypoint pair was confident enough to produce
one), and finally `, D` (back-facing/"de dos") or `, F` (facing camera/
"de face") appended after all the other text — the gate's decision is
always the last thing drawn. Lets the geometric decision be eyeballed
against real crops on every run, without needing a separate manual
visualization script.

### CLIP early-stop (3 agreeing votes → stop identifying)
`GSRPipeline.process_video` now keeps, per `track_id`, a running
`Counter[(number, color)]` of CLIP reads taken **only** on back-facing
frames. As soon as one `(number, color)` pair reaches
`CLIP_JERSEY_MIN_AGREEMENT` (default `3`, env-overridable) votes, that track
is locked: every later frame of that track reuses the locked
`(role, number, color)` and CLIP is never called again for it. A read of
`number == 100` (CLIP's "no legible number" sentinel) never counts toward a
vote, mirroring the sentinel handling `verify_jersey_qwen.py` used to do for
Qwen's ambiguous reads. Frames of a not-yet-locked track that aren't
back-facing reuse that track's last actual CLIP reading instead of calling
CLIP again.

Net effect: CLIP now runs only on (a) back-facing frames of (b) tracks not
yet locked — a small fraction of all frames — instead of on every frame of
every track.

### Network access on the (air-gapped) GPU cluster
The classic sbatch chain (`kpts.py` → `inference_soccernetGSR.py` →
`refine_tracklets.sh` → `write_json_file_team.py` → `visualize_prediction_results.py`)
makes **no** MinIO/S3 or PostgreSQL calls at all — it never imported them.
`jersey_model/database_manager.py` (PostgreSQL access) has been **removed
from this bundle**: its only caller was `api_finetune.py`'s
`save_predictions_to_db()` step, which is also removed — there is no
PostgreSQL reachable from this cluster, so persisting predictions to a DB
from here was dead on arrival. `api_finetune.py` now only writes its JSON/MP4
output to local disk (plus the pre-existing `upload_to_minio` call for the
MP4 — MinIO is the same class of "needs network" dependency; flag it too if
this cluster can't reach that endpoint either).

Other things to watch for an offline run (`jersey_model/fineTune.py` and
`sbatch/finetune.sbatch`, which used to hit `FINETUNE_API_BASE` over HTTP by
default, are removed from this bundle entirely — see §4):
- `pose_orientation.py`'s RTMPose model requires `RTMPOSE_ONNX_PATH` to
  point at an already-downloaded local `.onnx` file — it refuses to start
  rather than let `rtmlib` fall back to a bare alias (which would try to
  download weights from the internet). Download the export on a machine
  with internet access first.
- Pre-existing, not something this change touched: `CLIPFinetune.py` calls
  `clip.load("ViT-L/14")`, which downloads the CLIP backbone from OpenAI's
  CDN if it isn't already cached locally (`~/.cache/clip`). Make sure that
  cache is pre-populated before an offline run.

### Qwen-VL verification — disabled, not deleted
`jersey_model/verify_jersey_qwen.py` and `jersey_model/detectjersey_number.py`
are still on disk and still work standalone, but
`jersey_model/api_finetune.py::run_pipeline()` no longer calls the
`verify_jersey_qwen` step (it logs that it's skipped instead) — the
RTMPose-gated/early-stopped CLIP flow above now plays that role. To bring
Qwen verification back, restore the `run_python_step(job_id,
"verify_jersey_qwen", ...)` call that was removed from `run_pipeline()`
(see the comment left in its place).

---

## 6. Backlog — idées discutées, pas encore implémentées (2026-10-20)

Suite à une revue du papier SoccerNet-GSR (GS-HOTA = `LocSim × IdSim`, où
`IdSim` exige role+team+jersey *tous* corrects — voir §5 pour le contexte
RTMPose/CLIP déjà en place) : seule l'estimation d'orientation géométrique
de `pose_orientation.py` a été implémentée (signal continu basé sur l'ordre
gauche/droite épaules+hanches, en plus du signal de confiance face/torse
existant — voir le docstring du module pour le détail). Les items suivants
ont été proposés mais **pas implémentés** ; ils réutiliseraient la même
passe RTMPose/les mêmes keypoints déjà calculés par `estimate_orientation_batch()`.

### Reste du point (a) — pose RTMPose, usages non câblés
- **Position terrain par les chevilles** : remplacer le point
  centre-bas-de-bbox utilisé par `IDATR/create_court_file.py` (point
  projeté par l'homographie pour le calcul des coordonnées pitch) par le
  point milieu des deux chevilles (kpts 15/16 COCO-17), ou la cheville
  visible la plus basse si une seule est confiante. Objectif : corriger
  l'erreur de localisation quand la bbox est tronquée par une occlusion
  (le bas de boîte n'est alors plus le point de contact au sol réel).
- **Détection d'ID-switch via discontinuité de pose** : un switch
  d'identité dans une tracklet produit souvent un saut brutal
  d'orientation (signe/score de `estimate_orientation_batch`) ou une
  incohérence entre l'orientation et la direction de déplacement, en plus
  de la similarité ReID déjà utilisée. Signal à injecter dans
  `IDATR/refine_tracklets.py` pour aider à découper les tracklets
  polluées.

### Point (b) — assignation d'équipe sans passer par un nom de couleur CLIP
Aujourd'hui (`inference_soccernetGSR.py::predict_role_and_jersey_batch_clip`
+ `global_color_team_assignment`), l'équipe est déduite d'une similarité
CLIP contre une liste fixe de noms de couleurs anglais, puis les deux
couleurs les plus fréquentes sont mappées sur team 0/1 — fragile (maillots
proches visuellement, ombre, gardiens/arbitres hors du vote). Idée non
implémentée : clustering sur un descripteur visuel direct du torse
(embedding ou histogramme HSV sur la zone épaules-hanches, recadrée via les
keypoints RTMPose plutôt que la bbox entière), avec deux contraintes
dures : exclusion mutuelle intra-frame (deux joueurs co-visibles dans une
même frame ne peuvent pas être forcés dans des équipes opposées par erreur
de couleur) et cohérence temporelle par tracklet. L'orientation géométrique
du point (a) permettrait en bonus de séparer les stats couleur dos/face
pour les maillots non uniformes.

### Autres idées évoquées, non planifiées
- **(c) Fusion précoce de torses alignés par pose** : au lieu de voter sur
  N lectures CLIP indépendantes et bruitées par tracklet, aligner (par
  affine sur épaules+hanches) puis fusionner/super-résoudre les patches de
  torse les plus "de dos" avant une lecture unique du numéro.
- **(d) Seuil de décision calibré sur GS-HOTA** : remplacer le gate binaire
  par un score de lisibilité continu (combinant orientation + résolution
  du crop + confiance CLIP) et calibrer un seuil unique numéro-vs-`null`
  pour maximiser GS-HOTA directement, plutôt qu'un seuil arbitraire sur
  l'orientation seule.
- **(e) Relâcher l'appariement de tracklets à un seul chiffre** quand seul
  un chiffre du dossard est lisible (vue 3/4), sous contrainte même équipe
  + non-chevauchement temporel — repris du *future work* explicite du
  papier gagnant SoccerNet-GSR 2024.

**Prérequis commun à tout ce qui précède** : il n'y a aujourd'hui aucune
vérité terrain sur ce cluster (`data/` ne contient que des sorties
d'inférence, pas de `Labels-GameState.json`). Avant d'implémenter (b)/(c)/
(d)/(e), rapatrier le split SoccerNet-GSR `valid` annoté et brancher
l'évaluateur GS-HOTA de `sn-gamestate` pour mesurer l'effet réel de chaque
changement au lieu d'itérer à l'aveugle.
