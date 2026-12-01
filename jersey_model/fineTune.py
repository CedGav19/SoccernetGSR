import os
import sys
import json
import argparse
import requests
import cv2
import numpy as np
from PIL import Image
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ── Import CLIPFinetune ────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from CLIPFinetune import CLIPFinetune  # noqa: E402

# ── Defaults ───────────────────────────────────────────────────────────────────
DEFAULT_API_BASE     = os.environ.get("FINETUNE_API_BASE", "http://uefa.mont.priv:8080")
DEFAULT_IMG_DIR      = os.environ.get("IMG_DIR", "/data/img1")
DEFAULT_BASE_WEIGHTS = os.environ.get(
    "CLIP_BASE_WEIGHTS",
    os.path.join(BASE_DIR, "..", "checkpoints", "CLIP_Jersey.pth"),
)

EPOCHS     = 16
BATCH_SIZE = 16
LR         = 1e-4
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ── Label mappings ─────────────────────────────────────────────────────────────
ROLE_MAP   = {"player": 0, "goalkeeper": 1, "referee": 2, "ball": 3, "other": 4}
DIGIT_NONE = 10   # classe "pas de chiffre" (maillot inconnu)

def parse_jersey(jersey_str):
    """'24' → (2, 4)  |  '5' → (0, 5)  |  invalid → (10, 10)"""
    try:
        num = int(str(jersey_str).strip())
        if 0 <= num <= 99:
            return num // 10, num % 10
    except (ValueError, TypeError):
        pass
    return DIGIT_NONE, DIGIT_NONE

# ── Dataset ────────────────────────────────────────────────────────────────────
class SoccerCropDataset(Dataset):
    """
    Pré-extrait tous les crops à l'init : chaque frame est chargée UNE seule fois,
    les crops (petits) sont conservés en RAM, la frame entière est libérée.
    RAM bornée par la surface totale des crops, indépendante du nombre de frames.

    `groups` est une liste de {"predictions": [...], "img_dir": "..."} : chaque
    groupe correspond à une vidéo (les crops sont lus dans son propre img_dir).
    Le mode mono-vidéo n'est qu'un cas particulier à un seul groupe.
    """
    def __init__(self, groups: list, preprocess):
        self.preprocess = preprocess
        self.samples    = []

        for group in groups:
            self._add_group(group["predictions"], group["img_dir"])

    def _add_group(self, predictions: list, img_dir: str):
        # Regroupe les prédictions par frame pour ne lire chaque image qu'une fois
        by_frame: dict = defaultdict(list)
        for p in predictions:
            frame_num = p["image_id"][-6:]    # "3seg_5min_003000001" → "000001"
            bb        = p["bbox_image"]
            attrs     = p.get("attributes", {})

            role_label                 = ROLE_MAP.get(attrs.get("role", "other").lower(), 4)
            digit1_label, digit2_label = parse_jersey(attrs.get("jersey", ""))

            by_frame[frame_num].append({
                "x": bb["x"], "y": bb["y"],
                "w": bb["w"], "h": bb["h"],
                "role":   role_label,
                "digit1": digit1_label,
                "digit2": digit2_label,
            })

        # Pré-extraction : load frame → extract crops → free frame
        print(f"Pre-extracting crops from {len(by_frame)} frames in {img_dir} …")
        for frame_num, items in tqdm(by_frame.items()):
            path  = os.path.join(img_dir, f"{frame_num}.jpg")
            frame = cv2.imread(path)
            if frame is None:
                continue
            h_img, w_img = frame.shape[:2]

            for it in items:
                x  = max(0, int(it["x"]))
                y  = max(0, int(it["y"]))
                x2 = min(w_img, x + int(it["w"]))
                y2 = min(h_img, y + int(it["h"]))

                crop = frame[y:y2, x:x2]
                if crop.size == 0:
                    crop = np.zeros((64, 32, 3), dtype=np.uint8)

                # uint8 RGB en RAM (pas de tensor float pré-calculé : preprocess CLIP au getitem)
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

                self.samples.append({
                    "crop":   crop_rgb,
                    "role":   it["role"],
                    "digit1": it["digit1"],
                    "digit2": it["digit2"],
                })
            # `frame` est libérée à l'itération suivante

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        crop_pil = Image.fromarray(s["crop"])
        image_tensor = self.preprocess(crop_pil)   # CLIP preprocess → (3, H, W)

        return (
            image_tensor,
            torch.tensor(s["role"],   dtype=torch.long),
            torch.tensor(s["digit1"], dtype=torch.long),
            torch.tensor(s["digit2"], dtype=torch.long),
        )

# ── Main ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune CLIPFinetune on a single video.")
    p.add_argument("--video-name", required=True,
                   help="Base name of the video (no `_inferred` suffix). Used "
                        "for naming the saved weights file and as the segment "
                        "in the default API URL. Filesystem paths come from "
                        "--img-dir / --output-path; this arg does NOT touch "
                        "the disk on its own.")
    p.add_argument("--api-base", default=DEFAULT_API_BASE,
                   help=f"Base URL of the predictions API (default: {DEFAULT_API_BASE}).")
    p.add_argument("--api-url", default=None,
                   help="Full predictions URL override. If omitted, "
                        "<api-base>/verified_predictions/<video-name> is used. "
                        "Pass this when the API segment differs from --video-name "
                        "(e.g. when the verified predictions are stored under "
                        "<video-name>_inferred).")
    p.add_argument("--img-dir", default=DEFAULT_IMG_DIR,
                   help=f"Directory containing the frames (default: {DEFAULT_IMG_DIR}).")
    p.add_argument("--manifest", default=None,
                   help="Path to a JSON manifest for multi-video fine-tuning: a "
                        "list of {\"img_dir\": ..., \"predictions\": [...]}. When "
                        "given, it overrides --api-url/--img-dir and the model is "
                        "fine-tuned on the union of all listed videos (used by the "
                        "per-user overfitting flow).")
    p.add_argument("--output-path", default=None,
                   help="Where to save the fine-tuned weights. "
                        "Default: <jersey_model>/CLIP_finetunne_<video-name>.pth.")
    p.add_argument("--base-weights", default=DEFAULT_BASE_WEIGHTS,
                   help=f"Path to the baseline CLIPFinetune checkpoint loaded "
                        f"before fine-tuning (default: {DEFAULT_BASE_WEIGHTS}). "
                        f"Pass an empty string to start from scratch.")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LR)
    return p.parse_args()


def main():
    args = parse_args()

    output_path = args.output_path or os.path.join(BASE_DIR, f"CLIP_finetunne_{args.video_name}.pth")

    # 1. Build the training groups (one per video).
    if args.manifest:
        # Multi-video mode (per-user overfitting): predictions are embedded in
        # the manifest, each with its own img_dir.
        print(f"Loading manifest from {args.manifest} …")
        with open(args.manifest, "r") as f:
            groups = json.load(f)
        total = sum(len(g["predictions"]) for g in groups)
        print(f"  → {len(groups)} video(s), {total} predictions across all of them.")
    else:
        # Single-video mode: fetch verified predictions from the web API.
        api_url = args.api_url or f"{args.api_base.rstrip('/')}/verified_predictions/{args.video_name}"
        print(f"Fetching predictions from {api_url} …")
        response = requests.get(api_url)
        response.raise_for_status()
        predictions = response.json()["predictions"]
        print(f"  → {len(predictions)} predictions loaded.")
        groups = [{"img_dir": args.img_dir, "predictions": predictions}]

    # 2. Model
    print(f"Loading CLIPFinetune on {DEVICE} …")
    model = CLIPFinetune(freeze_clip=True).to(DEVICE)
    if args.base_weights and os.path.isfile(args.base_weights):
        print(f"  Loading baseline weights from {args.base_weights} …")
        state = torch.load(args.base_weights, map_location=DEVICE, weights_only=False)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"  [warn] missing keys: {len(missing)} (e.g. {missing[:3]})")
        if unexpected:
            print(f"  [warn] unexpected keys: {len(unexpected)} (e.g. {unexpected[:3]})")
    elif args.base_weights:
        print(f"  [warn] base weights not found at {args.base_weights} — starting from random init.")

    # 3. Dataset / DataLoader
    dataset    = SoccerCropDataset(groups, model.preprocess)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=0, pin_memory=(DEVICE == "cuda"))
    print(f"  → {len(dataset)} crops in dataset.")

    # 4. Optimizer (heads only — CLIP backbone & color_projection frozen)
    for p in model.color_projection.parameters():
        p.requires_grad = False

    trainable_params = [
        *model.role_classifier.parameters(),
        *model.digit1_classifier.parameters(),
        *model.digit2_classifier.parameters(),
    ]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)
    ce_loss   = nn.CrossEntropyLoss()

    # 5. Training loop
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        correct_role = correct_d1 = correct_d2 = 0
        total = 0

        for images, role_gt, digit1_gt, digit2_gt in tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}"):
            images    = images.to(DEVICE)
            role_gt   = role_gt.to(DEVICE)
            digit1_gt = digit1_gt.to(DEVICE)
            digit2_gt = digit2_gt.to(DEVICE)

            outputs = model(images)

            loss_role   = ce_loss(outputs["role_logits"],   role_gt)
            loss_digit1 = ce_loss(outputs["digit1_logits"], digit1_gt)
            loss_digit2 = ce_loss(outputs["digit2_logits"], digit2_gt)
            loss        = loss_role + loss_digit1 + loss_digit2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            #cross entropy loss  
            total_loss += loss.item() * images.size(0)

            # Accuracy tracking
            correct_role += (outputs["role_logits"].argmax(1) == role_gt).sum().item()
            correct_d1   += (outputs["digit1_logits"].argmax(1) == digit1_gt).sum().item()
            correct_d2   += (outputs["digit2_logits"].argmax(1) == digit2_gt).sum().item()
            total        += images.size(0)

        avg_loss = total_loss / total
        acc_role = 100 * correct_role / total
        acc_d1   = 100 * correct_d1   / total
        acc_d2   = 100 * correct_d2   / total
        print(f"  loss={avg_loss:.4f}  "
              f"role={acc_role:.1f}%  "
              f"digit1={acc_d1:.1f}%  "
              f"digit2={acc_d2:.1f}%")


    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"\nModel saved → {output_path}")

if __name__ == "__main__":
    main()
