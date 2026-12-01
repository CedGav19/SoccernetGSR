import os

# ── CUDA JIT workarounds for DGX Spark (GB10, sm_121) ─────────────────────────
os.environ["FLASH_ATTENTION_SKIP_CUDA_BUILD"] = "TRUE"
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.1"       # GB10 Blackwell = sm_121
os.environ["CUDA_CACHE_DISABLE"] = "0"             # allow kernel caching
os.environ["PYTORCH_JIT"] = "1"
# Force eager-mode reduction kernels instead of NVRTC JIT compilation.
# This avoids the "invalid value for --gpu-architecture" error when NVRTC
# doesn't yet fully support sm_121.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import re
import requests
import cv2
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# ── Config ─────────────────────────────────────────────────────────────────────
IMG_DIR   = os.environ.get("IMG_DIR", "/data/img1")
API_URL   = "http://uefa.mont.priv:8080/verified_predictions/seg_5min_003"
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

# Qwen3-VL-8B-Instruct-FP8 — meilleur compromis qualité/VRAM sur DGX Spark
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct-FP8"

# Mêmes valeurs que celles retournées par le modèle CLIP
# (cf. inference_soccernetGSR.py :: predict_role_and_jersey_batch_clip)
JERSEY_COLORS = [
    "Red", "Blue", "Green", "Yellow", "White", "Black", "Orange",
    "Purple", "Pink", "Brown", "Grey", "Charcoal", "Neon yellow",
]

# ── Initialisation du Modèle ──────────────────────────────────────────────────
print(f"Loading {MODEL_ID} on {DEVICE}...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype="auto",
    device_map="auto",
    attn_implementation="eager",
).eval()
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
# Padding à gauche : indispensable pour la génération batchée
# (sinon les tokens générés ne sont pas alignés après input_ids.shape[1]).
processor.tokenizer.padding_side = "left"

QUESTION_EXTRACT = (
    "Look at this football player's jersey.\n"
    "\n"
    "STRICT RULES — follow them exactly:\n"
    "- The player MUST be seen either directly from behind (full back visible) "
    "OR directly from the front (front torso/thigh visible). "
    "If the player is seen from the side or at a 3/4 angle (digits could be "
    "distorted, e.g. an 8 looking like a 3, or an 84 looking like a 34), "
    "return: 100,Unknown\n"
    "- Every digit of the number MUST be fully visible, sharp, and unambiguous. "
    "If any digit is cropped, folded, hidden by an arm/another player/the image "
    "border, or ambiguous, return: 100,Unknown\n"
    "- Do NOT guess. When in doubt, return 100,Unknown — it is better to refuse "
    "than to predict a wrong number.\n"
    "\n"
    "Otherwise, answer with EXACTLY two values separated by a comma and nothing else:\n"
    "1) the jersey number as an integer\n"
    "2) the jersey color, chosen STRICTLY from this list: "
    f"{', '.join(JERSEY_COLORS)}\n"
    "Format: <number>,<color>\n"
    "Example: 10,Red"
)


_PROMPT_CACHE: dict[str, str] = {}


def _get_prompt(question: str) -> str:
    """Cache le rendu du chat template (constant pour une question donnée)."""
    cached = _PROMPT_CACHE.get(question)
    if cached is not None:
        return cached
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }
    ]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    _PROMPT_CACHE[question] = rendered
    return rendered


def _ask_qwen(image_pil: Image.Image, question: str, max_new_tokens: int = 16) -> str:
    return _ask_qwen_batch([image_pil], question, max_new_tokens=max_new_tokens)[0]


def _ask_qwen_batch(
    images: list[Image.Image],
    question: str,
    max_new_tokens: int = 16,
) -> list[str]:
    """Inférence batchée : N crops -> N réponses brutes en un seul forward."""
    if not images:
        return []
    text_prompt = _get_prompt(question)

    inputs = processor(
        text=[text_prompt] * len(images),
        images=list(images),
        videos=None,
        return_tensors="pt",
        padding=True,
    ).to(DEVICE)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    output_ids = generated_ids[:, inputs.input_ids.shape[1]:]
    decoded = processor.batch_decode(output_ids, skip_special_tokens=True)
    return [s.strip() for s in decoded]


def _normalize_color(raw: str) -> str:
    """Ramène la réponse de Qwen sur l'enum CLIP (insensible à la casse)."""
    cleaned = raw.strip().strip(".").strip()
    lower = cleaned.lower()
    for c in JERSEY_COLORS:
        if c.lower() == lower:
            return c
    # Fallback: première couleur connue présente dans la chaîne
    for c in JERSEY_COLORS:
        if c.lower() in lower:
            return c
    return "Unknown"


def _parse_number_and_color(raw: str) -> tuple[int, str]:
    """Parse une réponse brute Qwen au format '<number>,<color>'."""
    line = raw.splitlines()[0] if raw else ""
    parts = line.split(",")

    number = 100
    color = "Unknown"
    if len(parts) >= 2:
        m = re.search(r"-?\d+", parts[0])
        if m:
            try:
                number = int(m.group(0))
            except ValueError:
                number = 100
        color = _normalize_color(parts[1])
    return number, color


def extract_number_and_color(image_pil: Image.Image) -> tuple[int, str]:
    """Retourne (jersey_number, jersey_color) — couleur alignée sur l'enum CLIP."""
    raw = _ask_qwen(image_pil, QUESTION_EXTRACT, max_new_tokens=24)
    return _parse_number_and_color(raw)


def extract_number_and_color_batch(
    images: list[Image.Image],
) -> list[tuple[int, str]]:
    """Version batchée — un seul forward Qwen pour N crops."""
    raws = _ask_qwen_batch(images, QUESTION_EXTRACT, max_new_tokens=24)
    return [_parse_number_and_color(r) for r in raws]


def annotate_crop(crop_bgr, number: int, color: str):
    """Écrit 'N:<number>  C:<color>' sur une copie du crop (BGR OpenCV)."""
    annotated = crop_bgr.copy()
    text = f"N:{number}  C:{color}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, min(annotated.shape[1], annotated.shape[0]) / 250.0)
    thickness = max(1, int(scale * 2))

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 3
    x0, y0 = 2, 2
    cv2.rectangle(
        annotated,
        (x0, y0),
        (x0 + tw + 2 * pad, y0 + th + baseline + 2 * pad),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        annotated,
        text,
        (x0 + pad, y0 + th + pad),
        font,
        scale,
        (0, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return annotated


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("Fetching predictions...")
    response = requests.get(API_URL)
    response.raise_for_status()
    all_predictions = response.json()["predictions"]

    # Répertoire de sortie pour les crops avec numéro visible
    iwn_dir = os.path.join(IMG_DIR, "IWN")
    os.makedirs(iwn_dir, exist_ok=True)

    filtered_predictions = []
    saved_count = 0

    print("Filtering images for visible jersey numbers...")
    for p in tqdm(all_predictions):
        role = p.get("attributes", {}).get("role", "other").lower()
        if role not in ["player", "goalkeeper"]:
            continue

        frame_num = p["image_id"][-6:]
        img_path = os.path.join(IMG_DIR, f"{frame_num}.jpg")
        frame = cv2.imread(img_path)

        if frame is None:
            continue

        bb = p["bbox_image"]
        x, y, w, h = int(bb["x"]), int(bb["y"]), int(bb["w"]), int(bb["h"])

        crop = frame[max(0, y):y+h, max(0, x):x+w]
        if crop.size == 0:
            continue

        crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        number, color = extract_number_and_color(crop_pil)
        # Sentinelle: le VLM renvoie 100 quand la vue est ambiguë
        # (joueur de biais, chiffre partiellement caché, etc.)
        if number == 100:
            continue

        filtered_predictions.append(p)

        annotated = annotate_crop(crop, number, color)
        save_name = f"{frame_num}_{x}_{y}_n{number}_{color.replace(' ', '-')}.jpg"
        cv2.imwrite(os.path.join(iwn_dir, save_name), annotated)
        saved_count += 1

    print(f"\nFiltering complete:")
    print(f"Total initial: {len(all_predictions)}")
    print(f"Total kept:    {len(filtered_predictions)}")
    print(f"Images saved:  {saved_count} → {iwn_dir}")


if __name__ == "__main__":
    main()
