"""
Post-inference verification of jersey number & color using Qwen3-VL.

Reads the tracking file produced by inference_soccernetGSR.py:
    DATA_DIR/test/<video_name>/interpolate_<video_name>.txt

For each track_id whose role is player/goalkeeper, samples frames in
dichotomous order (middle, quarters, eighths, ...), crops the bbox and
asks Qwen for (number, color). Votes accumulate per (number, color):
as soon as a non-100 number reaches 3 votes, the track is validated
and every row of that track_id is rewritten with that (number, color).

A prediction of 100 (ambiguous view) is never counted nor stops the
search — we keep sampling other frames.
"""

import os
import sys
import argparse
from collections import Counter

import cv2
import yaml
import pandas as pd
from PIL import Image
from tqdm import tqdm

# Make sibling module importable when run as a standalone script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectjersey_number import extract_number_and_color_batch  # noqa: E402


TRACK_COLUMNS = [
    "frame", "track_id", "x", "y", "w", "h",
    "score", "role", "jersey", "color", "team",
]

PLAYER_ROLES = {"player", "goalkeeper"}


def dichotomic_indices(n: int, max_count: int) -> list[int]:
    """Indices 0..n-1 visited in dichotomous order (middle, quarters, ...)."""
    if n <= 0:
        return []
    if n <= max_count:
        mid = n // 2
        order = [mid]
        for k in range(1, n):
            left = mid - k
            right = mid + k
            if 0 <= right < n:
                order.append(right)
            if 0 <= left < n and left != right:
                order.append(left)
        return order[:n]

    seen: set[int] = set()
    out: list[int] = []
    denom = 2
    while len(out) < max_count and denom <= 4 * n:
        for num in range(1, denom, 2):
            idx = (num * n) // denom
            if 0 <= idx < n and idx not in seen:
                seen.add(idx)
                out.append(idx)
                if len(out) >= max_count:
                    return out
        denom *= 2
    return out


def _crop_at(rows: pd.DataFrame, idx: int, img1_dir: str) -> Image.Image | None:
    """Charge la frame, crop la bbox, retourne un PIL.Image ou None si invalide."""
    row = rows.iloc[idx]
    frame_id = int(row["frame"])
    x, y = int(row["x"]), int(row["y"])
    w, h = int(row["w"]), int(row["h"])

    img_path = os.path.join(img1_dir, f"{frame_id:06d}.jpg")
    frame = cv2.imread(img_path)
    if frame is None:
        return None

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame.shape[1], x + w)
    y2 = min(frame.shape[0], y + h)
    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def verify_track(
    rows: pd.DataFrame,
    img1_dir: str,
    max_attempts: int,
    min_agreement: int,
    batch_size: int = 8,
) -> tuple[int, str, int] | None:
    """
    Sample frames dichotomously and query Qwen until min_agreement votes
    are reached on the same non-100 number.

    Crops are processed in mini-batches of `batch_size` so that a single
    Qwen forward pass handles several frames at once. Early-stop is
    evaluated between mini-batches (so we may overshoot by up to
    batch_size-1 attempts on the validating wave).

    Returns (number, color, attempts_used) or None if no vote ever collected.
    """
    rows = rows.reset_index(drop=True)
    order = dichotomic_indices(len(rows), max_attempts)

    votes: Counter = Counter()
    attempts = 0

    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        crops_pil = [c for c in (_crop_at(rows, idx, img1_dir) for idx in chunk) if c is not None]
        if not crops_pil:
            continue

        results = extract_number_and_color_batch(crops_pil)
        early_stop = None
        for number, color in results:
            attempts += 1
            # Sentinelle Qwen : vue ambiguë -> on ignore et on continue
            if number == 100:
                continue
            votes[(number, color)] += 1
            if votes[(number, color)] >= min_agreement and early_stop is None:
                early_stop = (number, color)

        if early_stop is not None:
            num, col = early_stop
            return num, col, attempts

    if votes:
        (num, col), _ = votes.most_common(1)[0]
        return num, col, attempts
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--video-name", required=True)
    parser.add_argument("--max-attempts", type=int, default=96,
                        help="Budget max de frames Qwen par track")
    parser.add_argument("--min-agreement", type=int, default=3,
                        help="Nombre de votes identiques (non-100) pour valider")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Nombre de crops envoyés en un seul forward Qwen")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    data_dir = cfg["DATA_DIR"]
    video_dir = os.path.join(data_dir, "test", args.video_name)
    img1_dir = os.path.join(video_dir, "img1")
    track_file = os.path.join(video_dir, f"interpolate_{args.video_name}.txt")

    if not os.path.exists(track_file):
        raise FileNotFoundError(f"Tracking file not found: {track_file}")

    df = pd.read_csv(track_file, header=None, names=TRACK_COLUMNS)
    df["role_lc"] = df["role"].astype(str).str.lower()

    player_tids = (
        df.loc[df["role_lc"].isin(PLAYER_ROLES), "track_id"].unique().tolist()
    )
    print(f"[verify_jersey_qwen] START verification: {len(player_tids)} player "
          f"tracks to verify (budget={args.max_attempts}, "
          f"agreement={args.min_agreement})", flush=True)

    validated = 0
    fallback = 0
    unchanged = 0
    changed = 0
    confirmed = 0
    skipped_short = 0

    for tid in tqdm(player_tids, desc="Qwen verify"):
        track_rows = df[(df["track_id"] == tid) & df["role_lc"].isin(PLAYER_ROLES)]
        if track_rows.empty:
            continue

        orig_jn = Counter(track_rows["jersey"].tolist()).most_common(1)[0][0]
        orig_color = Counter(track_rows["color"].tolist()).most_common(1)[0][0]
        n_rows = int((df["track_id"] == tid).sum())

        # Early-skip : impossible d'atteindre min_agreement sur un track trop court
        if len(track_rows) < args.min_agreement:
            skipped_short += 1
            print(f"[qwen] track {tid}: only {len(track_rows)} rows < "
                  f"min_agreement={args.min_agreement} -> kept original "
                  f"(jersey={orig_jn}, color={orig_color}, {n_rows} rows)",
                  flush=True)
            continue

        result = verify_track(
            track_rows, img1_dir,
            max_attempts=args.max_attempts,
            min_agreement=args.min_agreement,
            batch_size=args.batch_size,
        )
        if result is None:
            unchanged += 1
            print(f"[qwen] track {tid}: no vote collected -> kept original "
                  f"(jersey={orig_jn}, color={orig_color}, {n_rows} rows)",
                  flush=True)
            continue

        number, color, attempts = result
        mask = df["track_id"] == tid
        df.loc[mask, "jersey"] = number
        df.loc[mask, "color"] = color

        status = "validated" if attempts < args.max_attempts else "fallback"
        if attempts < args.max_attempts:
            validated += 1
        else:
            fallback += 1

        if str(orig_jn) != str(number) or str(orig_color) != str(color):
            changed += 1
            print(f"[qwen] track {tid}: jersey {orig_jn}->{number}, "
                  f"color {orig_color}->{color} ({status}, "
                  f"{attempts}/{args.max_attempts} attempts, "
                  f"{n_rows} rows overwritten)", flush=True)
        else:
            confirmed += 1
            print(f"[qwen] track {tid}: confirmed jersey={number}, "
                  f"color={color} ({status}, "
                  f"{attempts}/{args.max_attempts} attempts, "
                  f"{n_rows} rows)", flush=True)

    df = df.drop(columns=["role_lc"])
    df["frame"] = df["frame"].astype(str).str.zfill(6)
    df.to_csv(track_file, index=False, header=False)

    print(f"[verify_jersey_qwen] DONE validated={validated} "
          f"fallback={fallback} unchanged={unchanged} "
          f"skipped_short={skipped_short} "
          f"(changed={changed}, confirmed={confirmed})", flush=True)
    print(f"[verify_jersey_qwen] Updated {track_file}", flush=True)


if __name__ == "__main__":
    main()
