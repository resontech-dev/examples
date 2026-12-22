"""Build image-LoRA shards from your own pictures (or a small open style set).

Input, one of:
  * my_images/, each image optionally with a caption file next to it:
            001.jpg   001.txt      # "sks_mascot standing on a beach"
            002.png                # no .txt -> DEFAULT_CAPTION
    No pictures yet? ../FLUX.2-klein-4B_image-style_lora/collect_commons.py downloads a public-domain set.
    No captions? ../FLUX.2-klein-4B_image-style_lora/caption_images.py --long writes them.
  * a Hugging Face dataset with an image column and a caption column, used when
    my_images/ does not exist.

Put a rare trigger word in every caption ("sks_mascot", "acme_style") and use
it in prompts after training. 15-40 images is enough for one character or
product; 50-200 for a style. Use only images you have the rights to.

The worker resizes images to about RESOLUTION x RESOLUTION pixels (see
scripts/model_def.py) and keeps their aspect ratio.

Usage:
    pip install pillow                 # + datasets for the HF path
    python build_shards.py
"""
import io
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

# ── config ──────────────────────────────────────────────────────────────────
IMAGES_DIR = Path(__file__).resolve().parent / "my_images"
DEFAULT_CAPTION = "a photo of sks_mascot"
HF_DATASET = "Norod78/Yarn-art-style"  # 18 captioned images in one style; the card states no license
HF_SPLIT = "train"
IMAGE_FIELD = "image"
CAPTION_FIELD = "text"
NUM_SHARDS = 1                         # one per worker; several sites -> one shard each
MAX_SIDE = 1536                        # downscale larger images before zipping
OUT_DIR = Path(__file__).resolve().parent / "shards"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# ────────────────────────────────────────────────────────────────────────────


def iter_local(folder: Path):
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in EXTS:
            continue
        txt = path.with_suffix(".txt")
        caption = txt.read_text(encoding="utf-8").strip() if txt.exists() else DEFAULT_CAPTION
        yield Image.open(path), caption


def iter_hf():
    from datasets import load_dataset

    for ex in load_dataset(HF_DATASET, split=HF_SPLIT):
        yield ex[IMAGE_FIELD], ex[CAPTION_FIELD].strip()


def to_jpeg(img: Image.Image) -> bytes:
    img = ImageOps.exif_transpose(img).convert("RGB")      # phone photos carry their rotation in EXIF
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    local = IMAGES_DIR and Path(IMAGES_DIR).is_dir()
    print(f"source: {IMAGES_DIR if local else HF_DATASET}")
    items = [(to_jpeg(img), cap) for img, cap in (iter_local(Path(IMAGES_DIR)) if local else iter_hf()) if cap]
    if not items:
        sys.exit("No images found.")
    print(f"{len(items)} images, {len({c for _, c in items})} distinct captions")

    for i in range(NUM_SHARDS):
        part = items[i::NUM_SHARDS]
        zip_path = OUT_DIR / f"shard_{i}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            lines = []
            for j, (jpeg, cap) in enumerate(part):
                zf.writestr(f"images/{j:05d}.jpg", jpeg)
                lines.append(json.dumps({"image": f"images/{j:05d}.jpg", "caption": cap}, ensure_ascii=False))
            zf.writestr("data.jsonl", "\n".join(lines) + "\n")
        print(f"  -> {zip_path} ({len(part)} images, {zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
