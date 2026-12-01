"""
API pipeline — receives a video name, downloads from MinIO/S3,
extracts frames, and runs the full SoccerNet-GSR inference pipeline.

Endpoints:
    POST /start-pipeline    → launch full pipeline (video → JSON result)
    GET  /status/{job_id}   → poll status + logs
    GET  /jobs              → list all jobs
    GET  /health            → liveness check
"""

import os
import sys
import uuid
import time
import json
import shutil
import subprocess
import traceback
from concurrent.futures import ThreadPoolExecutor

import yaml
import torch
from minio import Minio
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import uvicorn

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))  # SoccernetGSR/

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR       = os.environ.get("DATA_DIR", os.path.join(PROJECT_DIR, "data"))
CONFIG_PATH    = os.environ.get("CONFIG_PATH", os.path.join(PROJECT_DIR, "configs", "config.yaml"))
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# MinIO / S3
MINIO_ENDPOINT   = os.environ.get("MINIO_ENDPOINT", "uefa.mont.priv:9000")
MINIO_ACCESS_KEY = os.environ.get("MINIO_ACCESS_KEY", "admin")
MINIO_SECRET_KEY = os.environ.get("MINIO_SECRET_KEY", "password_uefa")
MINIO_BUCKET     = os.environ.get("MINIO_BUCKET", "videos")
MINIO_SECURE     = os.environ.get("MINIO_SECURE", "false").lower() == "true"

# PostgreSQL
DB_HOST     = os.environ.get("DB_HOST", "uefa.mont.priv")
DB_PORT     = os.environ.get("DB_PORT", "5432")
DB_NAME     = os.environ.get("DB_NAME", "fatigue")
DB_USER     = os.environ.get("DB_USER", "admin")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "password123")

# Frame extraction
FRAME_FPS = int(os.environ.get("FRAME_FPS", "25"))

# ── Job tracking ──────────────────────────────────────────────────────────────
jobs: dict[str, dict] = {}

# Single-worker executor: ensures only one pipeline runs at a time. Additional
# jobs submitted while one is running stay queued in the executor's internal
# FIFO and keep status="queued" until a worker picks them up.
pipeline_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")


def _log(job_id: str, message: str):
    print(message, flush=True)
    jobs[job_id]["log"].append(message)


def _update_step(job_id: str, step: str):
    jobs[job_id]["current_step"] = step
    _log(job_id, f"── Step: {step}")


# ── Pipeline steps ────────────────────────────────────────────────────────────

def download_video(job_id: str, video_name: str, dest_path: str):
    """Download video from MinIO/S3 bucket."""
    _update_step(job_id, "download_video")

    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )

    # Try common extensions
    obj_name = None
    for ext in ["", ".mp4", ".mkv", ".avi", ".mov"]:
        candidate = f"{video_name}{ext}"
        try:
            client.stat_object(MINIO_BUCKET, candidate)
            obj_name = candidate
            break
        except Exception:
            continue

    if obj_name is None:
        raise FileNotFoundError(
            f"Video '{video_name}' not found in bucket '{MINIO_BUCKET}' "
            f"(tried .mp4, .mkv, .avi, .mov)"
        )

    _log(job_id, f"  Downloading s3://{MINIO_BUCKET}/{obj_name} → {dest_path}")
    client.fget_object(MINIO_BUCKET, obj_name, dest_path)
    _log(job_id, f"  Download complete ({os.path.getsize(dest_path) / 1e6:.1f} MB)")


def extract_frames(job_id: str, video_path: str, img1_dir: str):
    """Extract video frames to img1/ at FRAME_FPS fps."""
    _update_step(job_id, "extract_frames")
    os.makedirs(img1_dir, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", f"fps={FRAME_FPS}",
        "-q:v", "2",
        os.path.join(img1_dir, "%06d.jpg"),
    ]
    _log(job_id, f"  ffmpeg → {img1_dir} at {FRAME_FPS} fps")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-500:]}")

    n_frames = len([f for f in os.listdir(img1_dir) if f.endswith(".jpg")])
    _log(job_id, f"  Extracted {n_frames} frames")
    return n_frames


def upload_to_minio(job_id: str, local_file_path: str, remote_name: str):
    """Upload a file to MinIO/S3 bucket."""
    _update_step(job_id, "upload_to_minio")

    if not os.path.exists(local_file_path):
        raise FileNotFoundError(f"File not found: {local_file_path}")

    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )

    file_size = os.path.getsize(local_file_path)
    _log(job_id, f"  Uploading {remote_name} ({file_size / (1024*1024):.1f} MB) to s3://{MINIO_BUCKET}/{remote_name}")

    try:
        client.fput_object(
            MINIO_BUCKET,
            remote_name,
            local_file_path,
            content_type="video/mp4" if remote_name.endswith(".mp4") else "application/octet-stream",
        )
        _log(job_id, f"  Upload complete: s3://{MINIO_BUCKET}/{remote_name}")
    except Exception as exc:
        raise RuntimeError(f"Failed to upload to MinIO: {exc}")


def create_video_from_images(job_id: str, video_dir: str, output_video_path: str, fps: int = 25) -> bool:
    """
    Build a browser-compatible H.264 MP4 at `fps` from the frames under `video_dir`.

    Iteration is driven by <video_dir>/img1/ so every source frame is present in
    the output, even when no prediction was drawn for it. For each frame we
    prefer the overlay version produced by visualize_prediction_results.py
    (in <video_dir>/visualization/Predict_Visualization/<subdir>/) and fall back
    to the raw frame from img1/ when no overlay exists. Without this fallback,
    frames lacking any detection are silently dropped from the visualization
    folder and playback gets compressed/desynchronised.

    Output is encoded with libx264 baseline + yuv420p + faststart so it plays
    inside an HTML5 <video> tag with no transcoding needed.
    """
    _update_step(job_id, "create_mp4_video")

    img1_dir = os.path.join(video_dir, "img1")
    viz_root = os.path.join(video_dir, "visualization", "Predict_Visualization")

    if not os.path.isdir(img1_dir):
        _log(job_id, f"  img1/ not found: {img1_dir}")
        return False

    img1_files = sorted(
        f for f in os.listdir(img1_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not img1_files:
        _log(job_id, f"  No frames in {img1_dir}")
        return False

    viz_dir = None
    if os.path.isdir(viz_root):
        for d in sorted(os.listdir(viz_root)):
            full = os.path.join(viz_root, d)
            if os.path.isdir(full):
                viz_dir = full
                break

    n_total = len(img1_files)
    n_with_viz = 0

    stage_dir = os.path.join(video_dir, "_mp4_build")
    if os.path.isdir(stage_dir):
        shutil.rmtree(stage_dir, ignore_errors=True)
    os.makedirs(stage_dir, exist_ok=True)

    try:
        for idx, fname in enumerate(img1_files, start=1):
            viz_path = os.path.join(viz_dir, fname) if viz_dir else None
            if viz_path and os.path.isfile(viz_path):
                src = viz_path
                n_with_viz += 1
            else:
                src = os.path.join(img1_dir, fname)
            dst = os.path.join(stage_dir, f"{idx:06d}.jpg")
            try:
                os.link(src, dst)
            except (OSError, NotImplementedError):
                shutil.copy2(src, dst)

        _log(job_id, f"  Staged {n_total} frames ({n_with_viz} with overlays, {n_total - n_with_viz} originals)")
        _log(job_id, f"  Encoding H.264 baseline @ {fps} fps → {os.path.basename(output_video_path)}")

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-framerate", str(fps),
            "-start_number", "1",
            "-i", os.path.join(stage_dir, "%06d.jpg"),
            "-an",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-profile:v", "baseline",
            "-level", "3.0",
            "-movflags", "+faststart",
            "-r", str(fps),
            output_video_path,
        ]

        start = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        elapsed = time.time() - start

        if result.returncode == 0 and os.path.exists(output_video_path) and os.path.getsize(output_video_path) > 1000:
            size_mb = os.path.getsize(output_video_path) / (1024 * 1024)
            _log(job_id, f"  ✓ MP4 created ({size_mb:.1f} MB in {elapsed:.1f}s)")
            return True

        err_lines = (result.stderr or "").strip().splitlines()
        _log(job_id, f"  ✗ ffmpeg failed: {err_lines[-1] if err_lines else '(no stderr)'}")
        return False

    except subprocess.TimeoutExpired:
        _log(job_id, "  ✗ ffmpeg timeout (>900s)")
        return False
    except Exception as e:
        _log(job_id, f"  ✗ Exception: {str(e)[:200]}")
        return False
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)



def save_predictions_to_db(job_id: str, json_path: str, video_filename: str, user_id: int) -> int:
    """
    Load the predictions JSON produced by the pipeline and persist it to the
    database under `video_filename` (e.g. "<video_name>_inferred"), owned by
    `user_id`, so it can be retrieved later with the same name as the uploaded
    MinIO video.
    """
    _update_step(job_id, "save_predictions_to_db")

    from database_manager import DatabaseManager

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Predictions JSON not found: {json_path}")

    with open(json_path, "r") as f:
        data = json.load(f)

    predictions = data.get("predictions", [])
    if not predictions:
        _log(job_id, "  No predictions in JSON; skipping DB insert.")
        return 0

    # process_json_data derives the filename from predictions[0]['video_id'],
    # so we overwrite every video_id to match the uploaded MinIO object name.
    for p in predictions:
        p["video_id"] = video_filename

    db_config = {
        "host":     DB_HOST,
        "port":     DB_PORT,
        "dbname":   DB_NAME,
        "user":     DB_USER,
        "password": DB_PASSWORD,
    }
    s3_config = {
        "public_endpoint": MINIO_ENDPOINT,
        "access_key":      MINIO_ACCESS_KEY,
        "secret_key":      MINIO_SECRET_KEY,
    }

    dbm = DatabaseManager(db_config, s3_config)
    n_inserted = dbm.process_json_data(data, user_id)
    _log(job_id, f"  Inserted {n_inserted} predictions into DB under filename='{video_filename}' (user_id={user_id})")
    return n_inserted


def run_python_step(job_id: str, step_name: str, script: str, args: list[str] | None = None):
    """Run a Python script as a subprocess inside PROJECT_DIR."""
    _update_step(job_id, step_name)
    cmd = [sys.executable, script] + (args or [])
    _log(job_id, f"  Running: {' '.join(cmd)}")

    start = time.time()
    result = subprocess.run(
        cmd,
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        env={**os.environ, "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "0"},
    )
    elapsed = time.time() - start

    # Log last lines of stdout
    stdout_lines = result.stdout.strip().split("\n")
    for line in stdout_lines[-10:]:
        _log(job_id, f"    {line}")

    if result.returncode != 0:
        err_tail = result.stderr.strip().split("\n")[-10:]
        for line in err_tail:
            _log(job_id, f"    [ERR] {line}")
        raise RuntimeError(f"{step_name} failed (exit {result.returncode})")

    _log(job_id, f"  {step_name} completed in {elapsed:.1f}s")


def build_temp_config(video_name: str, clip_weights_path: str | None = None) -> str:
    """
    Create a temporary config.yaml pointing DATA_DIR to our video folder
    and DATA_SETS to ['test'] so all scripts find:
        DATA_DIR/test/<video_name>/img1/

    If `clip_weights_path` is provided, the config is forced to JERSEY_MODE=CLIP
    and CLIP.MODEL_PATH is overridden so inference uses the fine-tuned weights.
    """
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    # Override paths
    cfg["DATA_DIR"]  = DATA_DIR
    cfg["DATA_SETS"] = ["test"]

    suffix = f"_{video_name}"
    if clip_weights_path is not None:
        cfg["JERSEY_MODE"] = "CLIP"
        cfg.setdefault("CLIP", {})["MODEL_PATH"] = clip_weights_path
        suffix = f"_overfit_{video_name}"

    tmp_config = os.path.join(DATA_DIR, f"config{suffix}.yaml")
    with open(tmp_config, "w") as f:
        yaml.dump(cfg, f)
    return tmp_config


# ── Full pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(job_id: str, video_name: str, user_id: int):
    """
    Full pipeline matching pipeline.sbatch:
        1. Download video from MinIO
        2. Extract frames → data/test/<video_name>/img1/
        3. kpts.py              (keypoint / homography estimation)
        4. inference_soccernetGSR.py  (tracking + jersey detection)
        4bis. verify_jersey_qwen.py   (Qwen-VL dichotomous verification
                                       of jersey number & color per track)
        5. rmv_doub_bbox.py     (remove duplicate bboxes)
        6. gen_tracklets.py     (generate tracklets)
        7. refine_tracklets.py  (refine tracklets)
        8. create_court_file.py (court coordinate mapping)
        9. write_json_file_team.py   (final JSON output)
       10. visualize_prediction_results.py (optional viz)
       11. create_mp4_video (generate MP4 video from visualization frames)
       12. upload_mp4_to_minio (upload video as <video_name>_inferred.mp4)
       13. save_predictions_to_db (persist predictions under <video_name>_inferred)
    """
    try:
        jobs[job_id]["status"] = "running"
        t0 = time.time()

        # ── Directory structure ───────────────────────────────────────────
        video_dir = os.path.join(DATA_DIR, "test", video_name)
        img1_dir  = os.path.join(video_dir, "img1")
        os.makedirs(img1_dir, exist_ok=True)

        video_file = os.path.join(DATA_DIR, f"{video_name}.mp4")

        # ── 1. Download ──────────────────────────────────────────────────
        download_video(job_id, video_name, video_file)

        # ── 2. Extract frames ────────────────────────────────────────────
        n_frames = extract_frames(job_id, video_file, img1_dir)

        # ── Build temp config pointing to our DATA_DIR ────────────────────
        tmp_config = build_temp_config(video_name)
        config_args = ["--config", tmp_config]
        video_args  = ["--config", tmp_config, "--video-name", video_name]

        # ── 3. kpts.py ───────────────────────────────────────────────────
        kpts_data_root = os.path.join(DATA_DIR, "test")
        run_python_step(
            job_id, "kpts", "kpts.py",
            ["--data-root", kpts_data_root, "--video-name", video_name],
        )

        # ── 4. inference_soccernetGSR.py ─────────────────────────────────
        # Restrict inference to the single video we just extracted via
        # --video-name; the script otherwise scans every folder in
        # DATA_DIR/<split>/ and would re-process leftovers from prior runs.
        run_python_step(
            job_id, "inference",
            "inference_soccernetGSR.py",
            video_args,
        )

        # ── 4bis. verify_jersey_qwen.py ──────────────────────────────────
        # Dichotomous re-check of jersey number/color with Qwen3-VL.
        # Overwrites interpolate_<video>.txt per track_id when 3 non-100
        # votes agree.
        run_python_step(
            job_id, "verify_jersey_qwen",
            "jersey_model/verify_jersey_qwen.py",
            video_args,
        ) 

        # ── 5. rmv_doub_bbox.py ──────────────────────────────────────────
        # Scope each downstream step to this single video so leftover folders
        # in DATA_DIR/<split>/ from previous runs are ignored.
        run_python_step(
            job_id, "rmv_doub_bbox",
            "IDATR/rmv_doub_bbox.py",
            video_args,
        )

        # ── 6. gen_tracklets.py ──────────────────────────────────────────
        run_python_step(
            job_id, "gen_tracklets",
            "IDATR/gen_tracklets.py",
            video_args,
        )

        # ── 7. refine_tracklets.py ───────────────────────────────────────
        run_python_step(
            job_id, "refine_tracklets",
            "IDATR/refine_tracklets.py",
            video_args,
        )

        # ── 8. create_court_file.py ──────────────────────────────────────
        run_python_step(
            job_id, "create_court_file",
            "IDATR/create_court_file.py",
            video_args,
        )

        # ── 9. write_json_file_team.py ───────────────────────────────────
        run_python_step(
            job_id, "write_json",
            "write_json_file_team.py",
            video_args,
        )

        # ── 10. visualize ────────────────────────────────────────────────
        run_python_step(
            job_id, "visualize",
            "visualize_prediction_results.py",
            video_args,
        )

        # ── 11. create_mp4_video ─────────────────────────────────────────
        # Drive iteration from img1/ so frames without detections are kept
        # (and use their viz overlay only when one was produced); otherwise
        # the encoded video gets time-compressed and predictions desync.
        output_mp4_path = os.path.join(video_dir, f"{video_name}_visualization.mp4")
        video_created = create_video_from_images(job_id, video_dir, output_mp4_path, fps=FRAME_FPS)

        # ── 12. upload_mp4_to_minio ──────────────────────────────────────
        output_json = os.path.join(video_dir, f"{video_name}.json")
        if video_created and os.path.exists(output_mp4_path):
            inferred_video_name = f"{video_name}_inferred.mp4"
            upload_to_minio(job_id, output_mp4_path, inferred_video_name)

            # ── 13. save_predictions_to_db ───────────────────────────────
            # Persist the predictions JSON to the database using the same
            # base name as the uploaded MinIO object so they can be looked
            # up later via `<video_name>_inferred`.
            save_predictions_to_db(job_id, output_json, f"{video_name}_inferred", user_id)
        else:
            _log(job_id, "  Skipping upload: video file was not successfully created")

        # ── Done ─────────────────────────────────────────────────────────
        elapsed = time.time() - t0
        output_mp4 = os.path.join(video_dir, f"{video_name}_visualization.mp4")
        jobs[job_id]["status"]      = "done"
        jobs[job_id]["output_json"] = output_json
        jobs[job_id]["output_mp4"]  = output_mp4
        jobs[job_id]["n_frames"]    = n_frames
        _log(job_id, f"Pipeline complete in {elapsed / 60:.1f} min — {output_json}")

        # Cleanup downloaded video to save space
        if os.path.exists(video_file):
            os.remove(video_file)

    except Exception as exc:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"]  = str(exc)
        _log(job_id, f"PIPELINE FAILED: {exc}")
        _log(job_id, traceback.format_exc())


# ── Overfitting pipeline ──────────────────────────────────────────────────────
# L'overfitting "par utilisateur" interroge directement la base (cf. _make_dbm +
# get_verified_predictions_for_user) : plus besoin de joindre l'API web via HTTP.

_INFERRED_SUFFIX = "_inferred"
_OVERFIT_SUFFIX  = "_overfit"


def _make_dbm():
    """Instancie un DatabaseManager pointant sur la même base que le reste du pipeline."""
    from database_manager import DatabaseManager
    db_config = {
        "host":     DB_HOST,
        "port":     DB_PORT,
        "dbname":   DB_NAME,
        "user":     DB_USER,
        "password": DB_PASSWORD,
    }
    s3_config = {
        "public_endpoint": MINIO_ENDPOINT,
        "access_key":      MINIO_ACCESS_KEY,
        "secret_key":      MINIO_SECRET_KEY,
    }
    return DatabaseManager(db_config, s3_config)


def _base_from_filename(name: str) -> str:
    """`<base>_inferred` / `<base>_overfit` → `<base>` (nom du .mp4 dans MinIO)."""
    for suf in (_OVERFIT_SUFFIX, _INFERRED_SUFFIX):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def _ensure_frames(job_id: str, base_name: str) -> tuple[str, int]:
    """
    Garantit que les frames de `base_name` sont présentes dans
    data/test/<base_name>/img1/. Les télécharge + extrait depuis MinIO si absentes.
    Retourne (img1_dir, n_frames).
    """
    video_dir = os.path.join(DATA_DIR, "test", base_name)
    img1_dir  = os.path.join(video_dir, "img1")
    os.makedirs(img1_dir, exist_ok=True)

    existing = [f for f in os.listdir(img1_dir) if f.endswith(".jpg")]
    if existing:
        _log(job_id, f"  Frames already present for {base_name} ({len(existing)})")
        return img1_dir, len(existing)

    video_file = os.path.join(DATA_DIR, f"{base_name}.mp4")
    download_video(job_id, base_name, video_file)
    n = extract_frames(job_id, video_file, img1_dir)
    if os.path.exists(video_file):
        os.remove(video_file)
    return img1_dir, n


def _split_inferred_name(video_name: str) -> tuple[str, str]:
    """
    The endpoint receives the model name as `<base>_inferred` (matching the
    MinIO/DB filename of the classic pipeline). The local data directory is
    keyed by `<base>` only, but the verified-predictions API is keyed by the
    full `<base>_inferred` name.

    Returns (base_name, predictions_name).
    """
    if video_name.endswith(_INFERRED_SUFFIX):
        return video_name[: -len(_INFERRED_SUFFIX)], video_name
    return video_name, f"{video_name}{_INFERRED_SUFFIX}"


def run_overfitting_pipeline(job_id: str, video_name: str, user_id: int):
    """
    Overfitting "par utilisateur" :
      1. Garantit frames + kpts (.npy) pour la vidéo SÉLECTIONNÉE (ré-inférée).
      2. Récupère TOUTES les prédictions vérifiées de l'utilisateur (toutes ses
         vidéos), s'assure que les frames de chacune sont disponibles, et
         fine-tune CLIPFinetune sur l'union de ces données (via un manifeste).
      3. Ré-infère UNIQUEMENT la vidéo sélectionnée avec les nouveaux poids CLIP.
      4. Saute la vérification Qwen (par design) et exécute les étapes aval
         pour produire le JSON / MP4 / entrée DB finaux.

    Le résultat est uploadé sous `<base>_overfit.mp4` et persisté en DB sous
    `<base>_overfit` (propriété de l'utilisateur), sans écraser les sorties
    `_inferred` classiques.
    """
    try:
        jobs[job_id]["status"] = "running"
        t0 = time.time()

        # L'endpoint envoie `<base>_inferred`. Le dossier disque est indexé par
        # `<base>` ; on ne ré-infère QUE cette vidéo sélectionnée.
        base_name, predictions_name = _split_inferred_name(video_name)
        jobs[job_id]["base_name"]        = base_name
        jobs[job_id]["predictions_name"] = predictions_name
        _log(job_id, f"  [overfit] user_id={user_id}  base_name={base_name}")

        video_dir = os.path.join(DATA_DIR, "test", base_name)

        # ── 1. Frames + kpts de la vidéo cible (ré-inférence) ────────────
        img1_dir, n_frames = _ensure_frames(job_id, base_name)
        existing_npy = [f for f in os.listdir(img1_dir) if f.endswith(".npy")]
        if existing_npy:
            _log(job_id, f"  Kpts already computed ({len(existing_npy)} .npy) — skipping kpts")
        else:
            run_python_step(
                job_id, "kpts", "kpts.py",
                ["--data-root", os.path.join(DATA_DIR, "test"), "--video-name", base_name],
            )

        # ── 2. Agréger TOUTES les données vérifiées de l'utilisateur ─────
        _update_step(job_id, "gather_user_verified")
        dbm = _make_dbm()
        verified_by_video = dbm.get_verified_predictions_for_user(user_id)
        total_preds = sum(len(v) for v in verified_by_video.values())
        _log(job_id, f"  [overfit] {len(verified_by_video)} vidéo(s), "
                     f"{total_preds} prédictions vérifiées pour user {user_id}")
        if total_preds == 0:
            raise RuntimeError(
                f"Aucune prédiction vérifiée pour l'utilisateur {user_id} — "
                f"rien sur quoi fine-tuner."
            )

        # Pour chaque vidéo source : garantir ses frames, construire une entrée
        # de manifeste {img_dir, predictions} pour le dataset multi-vidéos.
        groups = []
        for vfilename, preds in verified_by_video.items():
            vbase = _base_from_filename(vfilename)
            v_img1_dir, _ = _ensure_frames(job_id, vbase)
            groups.append({"img_dir": v_img1_dir, "predictions": preds})

        manifest_path = os.path.join(DATA_DIR, f"overfit_manifest_user{user_id}.json")
        with open(manifest_path, "w") as f:
            json.dump(groups, f)
        _log(job_id, f"  [overfit] manifeste multi-vidéos → {manifest_path}")

        # ── 3. Fine-tune CLIP sur l'union des données de l'utilisateur ───
        clip_weights_path = os.path.join(BASE_DIR, f"CLIP_finetunne_user{user_id}.pth")
        run_python_step(
            job_id, "finetune_clip",
            "jersey_model/fineTune.py",
            [
                "--video-name",  base_name,
                "--manifest",    manifest_path,
                "--output-path", clip_weights_path,
            ],
        )
        if not os.path.exists(clip_weights_path):
            raise RuntimeError(f"Fine-tuned weights not produced at {clip_weights_path}")
        _log(job_id, f"  Fine-tuned CLIP weights → {clip_weights_path}")

        # ── 4. Build a config that forces CLIP + the new weights ─────────
        tmp_config = build_temp_config(base_name, clip_weights_path=clip_weights_path)
        video_args = ["--config", tmp_config, "--video-name", base_name]
        _log(job_id, f"  Using overfit config: {tmp_config} (JERSEY_MODE=CLIP)")

        # ── 5. Re-run inference with the new CLIP head ───────────────────
        run_python_step(
            job_id, "inference",
            "inference_soccernetGSR.py",
            video_args,
        )

        # ── 6. Skip verify_jersey_qwen (per design) ──────────────────────
        _log(job_id, "  Skipping verify_jersey_qwen (overfitting flow)")

        # ── 7. Downstream tracklet / court / JSON / viz steps ────────────
        run_python_step(job_id, "rmv_doub_bbox",     "IDATR/rmv_doub_bbox.py",     video_args)
        run_python_step(job_id, "gen_tracklets",     "IDATR/gen_tracklets.py",     video_args)
        run_python_step(job_id, "refine_tracklets",  "IDATR/refine_tracklets.py",  video_args)
        run_python_step(job_id, "create_court_file", "IDATR/create_court_file.py", video_args)
        run_python_step(job_id, "write_json",        "write_json_file_team.py",    video_args)
        run_python_step(job_id, "visualize",        "visualize_prediction_results.py", video_args)

        # ── 8. MP4 + upload + DB (under "_overfit" suffix) ───────────────
        output_mp4_path = os.path.join(video_dir, f"{base_name}_overfit.mp4")
        video_created = create_video_from_images(job_id, video_dir, output_mp4_path, fps=FRAME_FPS)

        output_json = os.path.join(video_dir, f"{base_name}.json")
        if video_created and os.path.exists(output_mp4_path):
            overfit_video_name = f"{base_name}_overfit.mp4"
            upload_to_minio(job_id, output_mp4_path, overfit_video_name)
            save_predictions_to_db(job_id, output_json, f"{base_name}_overfit", user_id)
        else:
            _log(job_id, "  Skipping upload: video file was not successfully created")

        elapsed = time.time() - t0
        jobs[job_id]["status"]       = "done"
        jobs[job_id]["output_json"]  = output_json
        jobs[job_id]["output_mp4"]   = output_mp4_path
        jobs[job_id]["clip_weights"] = clip_weights_path
        jobs[job_id]["n_frames"]     = n_frames
        _log(job_id, f"Overfitting pipeline complete in {elapsed / 60:.1f} min — {output_json}")

    except Exception as exc:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"]  = str(exc)
        _log(job_id, f"OVERFIT PIPELINE FAILED: {exc}")
        _log(job_id, traceback.format_exc())


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(title="SoccerNet-GSR Pipeline API")


@app.post("/start-pipeline")
async def start_pipeline(video_name: str, user_id: int):
    """
    Launch the full inference pipeline for a video.

    - **video_name**: name of the video in the MinIO bucket (without extension).
      The video will be downloaded, split into frames, and processed through
      the complete pipeline (kpts → tracking → tracklets → JSON).
    - **user_id**: owner of the video (forwarded by the web API from the JWT).
      Used to stamp the resulting `<video_name>_inferred` DB entry.
    """
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "job_id":       job_id,
        "video_name":   video_name,
        "user_id":      user_id,
        "status":       "queued",
        "current_step": "",
        "log":          [],
    }
    _log(job_id, f"  MinIO endpoint={MINIO_ENDPOINT} bucket={MINIO_BUCKET} secure={MINIO_SECURE}")
    pipeline_executor.submit(run_pipeline, job_id, video_name, user_id)

    return {"job_id": job_id, "status": "queued", "video_name": video_name}


@app.post("/start-overfitting")
async def start_overfitting(video_name: str, user_id: int):
    """
    Fine-tune CLIPFinetune on ALL of the user's verified predictions (every one
    of their videos), then re-run inference on the selected `video_name` with the
    new CLIP weights and produce a fresh JSON / MP4 / DB entry — without Qwen
    verification.

    - **video_name**: video / segment to re-infer (in MinIO).
    - **user_id**: owner whose verified data is aggregated for fine-tuning
      (forwarded by the web API from the JWT).

    Frames and kpts are reused from `data/test/<video_name>/img1/` if present.
    """
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "job_id":       job_id,
        "video_name":   video_name,
        "user_id":      user_id,
        "status":       "queued",
        "current_step": "",
        "log":          [],
        "kind":         "overfit",
    }
    _log(job_id, f"  [overfit] MinIO endpoint={MINIO_ENDPOINT} bucket={MINIO_BUCKET} secure={MINIO_SECURE}")
    _log(job_id, f"  [overfit] user_id={user_id}")
    pipeline_executor.submit(run_overfitting_pipeline, job_id, video_name, user_id)

    return {"job_id": job_id, "status": "queued", "video_name": video_name, "kind": "overfit"}


@app.get("/status/{job_id}")
def get_status(job_id: str):
    """Return current status, step, and logs of a pipeline job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/result/{job_id}")
def get_result(job_id: str):
    """Download the output JSON once the pipeline is done."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(
            status_code=409,
            detail=f"Job is not done yet (status: {job['status']}, step: {job.get('current_step', '')})"
        )

    json_path = job.get("output_json")
    if not json_path or not os.path.exists(json_path):
        raise HTTPException(status_code=404, detail="Output JSON not found on disk")

    return FileResponse(
        json_path,
        media_type="application/json",
        filename=os.path.basename(json_path),
    )


@app.get("/result-video/{job_id}")
def get_result_video(job_id: str):
    """Download the output MP4 visualization video once the pipeline is done."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(
            status_code=409,
            detail=f"Job is not done yet (status: {job['status']}, step: {job.get('current_step', '')})"
        )

    mp4_path = job.get("output_mp4")
    if not mp4_path or not os.path.exists(mp4_path):
        raise HTTPException(status_code=404, detail="Output MP4 video not found on disk")

    return FileResponse(
        mp4_path,
        media_type="video/mp4",
        filename=os.path.basename(mp4_path),
    )


@app.get("/jobs")
def list_jobs():
    """List all jobs and their statuses."""
    return [
        {
            "job_id":       jid,
            "video_name":   j["video_name"],
            "status":       j["status"],
            "current_step": j.get("current_step", ""),
        }
        for jid, j in jobs.items()
    ]


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

