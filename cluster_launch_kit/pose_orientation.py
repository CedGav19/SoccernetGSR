"""
Pose-based player-orientation gating for CLIP jersey-number identification.

RTMPose (top-down, via `rtmlib`) is run on the existing YOLOX/Deep_EIoU
detections to decide whether a player is facing away from the camera
("de dos"). Jersey numbers are only legible from behind, so
`inference_soccernetGSR.py` only trusts the jersey-CLIP head's digit on
crops this module flags as back-facing, instead of replacing YOLOX with a
full detection+pose model (RTMO) -- YOLOX already detects/tracks every
player correctly and there is no reason to touch it.

We use `rtmlib` rather than the full OpenMMLab stack (mmcv/mmdet/mmpose)
because it is a plain `pip install` (onnxruntime backend, no custom-op
compilation), which matters on the cluster/NGC image where the dependency
set is already fragile (see cluster_launch_kit/docker_reference/).

IMPORTANT -- offline cluster: by default `rtmlib` resolves a bare model
alias (e.g. "rtmpose-m") to a URL and downloads the ONNX weights on first
use. The GPU cluster this runs on has no internet access, so this module
*requires* `RTMPOSE_ONNX_PATH` to point at an already-downloaded local
`.onnx` file -- it never passes a bare alias to `rtmlib`, so it can never
trigger a download. Download the export once on a machine with internet
access and copy/scp the `.onnx` file onto the cluster before running this.

--------------------------------------------------------------------------
Orientation signal -- geometric only
--------------------------------------------------------------------------
An earlier version of this module decided back/front from keypoint
*confidence* alone: a player was called back-facing when the torso
keypoints (shoulders/hips) were confidently detected while the facial
keypoints (nose/eyes/ears) were not. That signal was dropped -- it is
noisy in both directions: from behind, the ears are often still visible
and confidently scored by RTMPose, and from a 3/4 angle the face keypoints
can be weak even though the player is still mostly facing the camera.
Mixing it with the geometric signal below just added a fallback that fired
on exactly the frames where it was least trustworthy.

The orientation decision now comes purely from geometry, based on how a
body physically rotates: COCO-17 keypoints 5/6 ("left_shoulder"/
"right_shoulder") and 11/12 ("left_hip"/"right_hip") are anatomical
labels -- they identify the subject's *own* left/right side, not
"whichever one is on the left of the image". When a player faces the
camera, their anatomical right shoulder projects to the left side of the
image (mirror effect of facing someone); when they turn their back to the
camera, that mapping flips: their anatomical left shoulder is now the one
on the image-left.

Concretely, writing x[i] for the image x-coordinate of keypoint i:
    x[LEFT_SHOULDER] > x[RIGHT_SHOULDER]   -> facing the camera ("de face")
    x[LEFT_SHOULDER] < x[RIGHT_SHOULDER]   -> back to the camera ("de dos")
and the same relation holds for the hip pair. This only requires the pose
model to localize the two keypoints and to label anatomical sides
correctly (which RTMPose does from visual cues such as hair/ear shape, not
from image position) -- it says nothing about *how confident* either
keypoint is, which was exactly the blind spot of the dropped heuristic.

Each pair (shoulders, hips) only contributes a sign when *both* of its
keypoints clear `GEOM_KEYPOINT_CONF_THRESH`; a weak pair is dropped
instead of injecting a coin-flip sign. The two pairs are then combined
into a confidence-weighted score in [-1, 1] (positive = back-facing). If
neither pair is confident enough, no decision is made and the frame is
treated as not-back-facing (conservative: no geometric evidence means the
jersey digit on this frame is not trusted).

The continuous score (and the per-pair diagnostics) is exposed via
`estimate_orientation_batch()`, which `inference_soccernetGSR.py` now calls
directly: it uses the `back_facing` decision for the jersey-digit gate as
before, and the `score`/confidences to save a 1-in-N annotated debug crop
(see `save_orientation_debug_crop` there, and `<video>/orientation_debug/`
under `DATA_DIR`). An ankle-based ground point / yaw-discontinuity
ID-switch check could reuse the same RTMPose forward pass but is not wired
up yet; see CLAUDE.md's backlog section. `is_back_facing_batch()` keeps a
boolean-list convenience wrapper for simpler callers (e.g.
`check_pose_orientation.py`).
"""
import os

import numpy as np

# COCO-17 keypoint layout produced by RTMPose.
_LEFT_SHOULDER, _RIGHT_SHOULDER = 5, 6
_LEFT_HIP, _RIGHT_HIP = 11, 12

# Local path to an already-downloaded RTMPose ONNX export. No default: an
# empty/missing value fails loudly instead of silently falling back to an
# alias that `rtmlib` would try to download from the internet.
RTMPOSE_ONNX_PATH = os.environ.get("RTMPOSE_ONNX_PATH", "")
RTMPOSE_INPUT_SIZE = tuple(
    int(x) for x in os.environ.get("RTMPOSE_INPUT_SIZE", "192,256").split(",")
)
RTMPOSE_DEVICE = os.environ.get("RTMPOSE_DEVICE", "cuda")
RTMPOSE_BACKEND = os.environ.get("RTMPOSE_BACKEND", "onnxruntime")

# Minimum confidence *each* keypoint of a shoulder/hip pair needs before the
# geometric left/right-ordering signal from that pair is trusted at all.
# Below this, the pair's ordering is noise and the pair is dropped from the
# geometric vote instead of injecting a coin-flip sign into it.
GEOM_KEYPOINT_CONF_THRESH = float(os.environ.get("BACKFACING_GEOM_KEYPOINT_CONF_THRESH", "0.3"))

# Final decision threshold on the blended geometric score in [-1, 1]. 0.0
# keeps the decision symmetric; raise it to require stronger evidence
# before a frame is trusted enough to let CLIP's jersey digit through.
BACK_FACING_SCORE_THRESH = float(os.environ.get("BACKFACING_SCORE_THRESH", "0.0"))


def _pair_signal(keypoints, scores, left_idx, right_idx, conf_thresh):
    """Geometric back/front sign from one anatomical left/right keypoint pair.

    Returns (sign, pair_confidence):
      sign  -- +1.0 if the anatomical-right keypoint is to the image-right
               of the anatomical-left keypoint (back-facing ordering,
               matching the module docstring's x[LEFT] < x[RIGHT] case),
               -1.0 for the opposite (facing-camera ordering), 0.0 if the
               two keypoints land at (near) the same x (ambiguous, e.g. a
               pure profile view).
      pair_confidence -- min of the two keypoints' scores; 0.0 (sign forced
               to 0.0 too) if either keypoint is below `conf_thresh`, so a
               weak pair never contributes a spurious sign to the blend.
    """
    left_conf = float(scores[left_idx])
    right_conf = float(scores[right_idx])
    pair_conf = min(left_conf, right_conf)
    if pair_conf < conf_thresh:
        return 0.0, 0.0

    dx = float(keypoints[right_idx][0]) - float(keypoints[left_idx][0])
    sign = float(np.sign(dx))  # +1 back-facing ordering, -1 facing-camera, 0 tie
    return sign, pair_conf


class PoseOrientationEstimator:
    """Wraps an RTMPose top-down model to estimate player back/front orientation."""

    def __init__(self, device: str = None, onnx_path: str = None):
        try:
            from rtmlib import RTMPose
        except ImportError as exc:
            raise ImportError(
                "rtmlib is required for back-facing detection "
                "(pip install rtmlib). See cluster_launch_kit/requirements.txt."
            ) from exc

        onnx_path = onnx_path or RTMPOSE_ONNX_PATH
        if not onnx_path:
            raise RuntimeError(
                "RTMPOSE_ONNX_PATH is not set. This cluster has no internet "
                "access, so a bare rtmlib model alias (which would trigger a "
                "download) is refused. Download an RTMPose ONNX export on a "
                "machine with internet access, copy it onto the cluster, and "
                "set RTMPOSE_ONNX_PATH to its local path."
            )

        # Passing a local file path (never a bare alias) guarantees rtmlib
        # loads weights from disk and never reaches out to the network.
        self.model = RTMPose(
            onnx_model=onnx_path,
            model_input_size=RTMPOSE_INPUT_SIZE,
            backend=RTMPOSE_BACKEND,
            device=device or RTMPOSE_DEVICE,
        )

    def estimate_orientation_batch(self, frame_bgr: np.ndarray, bboxes_xyxy: list) -> list:
        """One RTMPose forward pass covering every bbox in `frame_bgr`.

        Running pose top-down on the full frame + bbox list (rather than on
        pre-cropped patches) is both the correct way to use a top-down model
        and lets every detection in a frame share a single forward pass.

        Args:
            frame_bgr: full frame as read by cv2 (BGR).
            bboxes_xyxy: list of [x1, y1, x2, y2] boxes, one per detection.

        Returns:
            List of dicts, one per bbox (same order as `bboxes_xyxy`), each
            with:
              back_facing    -- bool, the final gated decision.
              score          -- float in [-1, 1], confidence-weighted
                                 geometric back-facing score (positive =
                                 back), 0.0 when no pair was confident
                                 enough to contribute.
              shoulder_conf   -- float, confidence of the shoulder pair (0.0
                                 if either keypoint was below threshold).
              hip_conf        -- float, confidence of the hip pair (0.0 if
                                 either keypoint was below threshold).
              geom_available  -- bool, whether at least one of the
                                 shoulder/hip pairs was confident enough to
                                 produce a decision at all.
        """
        if not bboxes_xyxy:
            return []

        bboxes = np.asarray(bboxes_xyxy, dtype=np.float32)
        keypoints, scores = self.model(frame_bgr, bboxes=bboxes)

        results = []
        for kp, kp_scores in zip(keypoints, scores):
            shoulder_sign, shoulder_conf = _pair_signal(
                kp, kp_scores, _LEFT_SHOULDER, _RIGHT_SHOULDER, GEOM_KEYPOINT_CONF_THRESH
            )
            hip_sign, hip_conf = _pair_signal(
                kp, kp_scores, _LEFT_HIP, _RIGHT_HIP, GEOM_KEYPOINT_CONF_THRESH
            )
            weight_sum = shoulder_conf + hip_conf
            geom_available = weight_sum > 0.0
            score = (
                (shoulder_sign * shoulder_conf + hip_sign * hip_conf) / weight_sum
                if geom_available
                else 0.0
            )

            # No geometric evidence at all -> no decision can be trusted;
            # default conservatively to "not back-facing" (don't let a
            # jersey digit through on a frame we can't actually judge).
            is_back = geom_available and (score > BACK_FACING_SCORE_THRESH)

            results.append({
                "back_facing": is_back,
                "score": score,
                "shoulder_conf": shoulder_conf,
                "hip_conf": hip_conf,
                "geom_available": geom_available,
            })
        return results

    def is_back_facing_batch(self, frame_bgr: np.ndarray, bboxes_xyxy: list) -> list:
        """Boolean-list convenience wrapper over `estimate_orientation_batch`.

        `inference_soccernetGSR.py` calls `estimate_orientation_batch`
        directly (it also needs the continuous score, e.g. for the
        orientation-gate debug crops), so this wrapper is a convenience
        for any simpler caller -- e.g. `check_pose_orientation.py` -- that
        only needs the boolean decision.
        """
        return [r["back_facing"] for r in self.estimate_orientation_batch(frame_bgr, bboxes_xyxy)]

    def is_back_facing(self, crop_bgr: np.ndarray) -> bool:
        """Single-crop convenience variant (pose run on the whole crop)."""
        h, w = crop_bgr.shape[:2]
        return self.is_back_facing_batch(crop_bgr, [[0, 0, w, h]])[0]


if __name__ == "__main__":
    # Lightweight sanity check for the geometric sign convention, runnable
    # with just numpy (no rtmlib/onnxruntime/model file needed): builds
    # synthetic COCO-17 keypoints for a canonical "facing camera" pose and
    # its "back to camera" mirror, and checks `_pair_signal` agrees with the
    # derivation in the module docstring.
    kp = np.zeros((17, 2), dtype=np.float32)
    sc = np.full((17,), 0.9, dtype=np.float32)

    # Facing the camera: anatomical right shoulder/hip on image-left (smaller x).
    kp[_LEFT_SHOULDER] = [60, 50]
    kp[_RIGHT_SHOULDER] = [20, 50]
    kp[_LEFT_HIP] = [58, 90]
    kp[_RIGHT_HIP] = [22, 90]
    sign, conf = _pair_signal(kp, sc, _LEFT_SHOULDER, _RIGHT_SHOULDER, GEOM_KEYPOINT_CONF_THRESH)
    assert sign < 0, "facing-camera pose should give a negative (front) sign"
    print(f"facing-camera shoulder sign={sign:+.1f} conf={conf:.2f} (expected negative)")

    # Back to the camera: ordering flips.
    kp[_LEFT_SHOULDER] = [20, 50]
    kp[_RIGHT_SHOULDER] = [60, 50]
    kp[_LEFT_HIP] = [22, 90]
    kp[_RIGHT_HIP] = [58, 90]
    sign, conf = _pair_signal(kp, sc, _LEFT_SHOULDER, _RIGHT_SHOULDER, GEOM_KEYPOINT_CONF_THRESH)
    assert sign > 0, "back-facing pose should give a positive (back) sign"
    print(f"back-facing shoulder sign={sign:+.1f} conf={conf:.2f} (expected positive)")

    # Low-confidence keypoint must zero out the pair instead of guessing.
    sc_weak = sc.copy()
    sc_weak[_RIGHT_SHOULDER] = 0.05
    sign, conf = _pair_signal(kp, sc_weak, _LEFT_SHOULDER, _RIGHT_SHOULDER, GEOM_KEYPOINT_CONF_THRESH)
    assert sign == 0.0 and conf == 0.0, "low-confidence keypoint should drop the pair"
    print(f"weak-confidence pair sign={sign:+.1f} conf={conf:.2f} (expected 0.0/0.0)")

    print("pose_orientation.py self-check OK")
