"""Build Wan2.2 LoRA shards from your own clips and pictures (or an open demo effect).

Input, one of:
  * a folder of videos and images, each with a caption file next to it:
        my_clips/
            pour.mp4   pour.txt     # "honeypour, honey pours over a wooden spoon, slow motion"
            mug.jpg    mug.txt      # a still image is a clip of one frame
            spin.mov                # no .txt -> DEFAULT_CAPTION
  * the demo set HF_DATASET: 47 short clips of a hydraulic press.

Every video is resampled to 24 fps, cut into pieces of FRAMES frames, center
cropped and resized; vertical videos stay vertical. Frames are stored as JPEG,
so the worker needs no video decoder.

Put a rare trigger word in every caption and describe the rest of the scene:
what you leave out of the caption is what the adapter learns to add by itself.
Use only footage you have the rights to, and ask people before you train on them.

Usage:
    pip install pillow imageio imageio-ffmpeg     # + huggingface_hub for the demo
    python build_shards.py
"""
import io
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

# ── config ──────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
CLIPS_DIR = HERE / "my_clips"          # None = use HF_DATASET
DEFAULT_CAPTION = "mystyle"
HF_DATASET = "finetrainers/crush-smol" # cut from YouTube videos, no license stated: private tests only
WIDTH, HEIGHT = 832, 480               # multiples of 32; swapped for vertical sources
FRAMES = 49                            # 4k+1; 49 = 2 s at 24 fps
PIECES_PER_VIDEO = 2                   # long videos give at most this many pieces
NUM_SHARDS = 1                         # one per worker; several sites -> one shard each
OUT_DIR = HERE / "shards"
FPS = 24
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
# ────────────────────────────────────────────────────────────────────────────


def fit(img: Image.Image) -> Image.Image:
    """Center-crop to the training shape, in the orientation of the source."""
    w, h = (WIDTH, HEIGHT) if img.width >= img.height else (HEIGHT, WIDTH)
    scale = max(w / img.width, h / img.height)
    img = img.convert("RGB").resize((max(w, round(img.width * scale)), max(h, round(img.height * scale))), Image.LANCZOS)
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def video_pieces(path: Path):
    """Pieces of FRAMES frames at 24 fps, read in order without holding the whole video."""
    import imageio.v2 as imageio

    reader = imageio.get_reader(path, format="ffmpeg")
    source_fps = reader.get_meta_data()["fps"]
    piece, wanted, made = [], 0, 0
    for i, frame in enumerate(reader):
        # Each output frame k is the source frame shown at k / 24 s.
        while made < PIECES_PER_VIDEO and round(wanted * source_fps / FPS) == i:
            piece.append(fit(Image.fromarray(frame)))
            wanted += 1
            if len(piece) == FRAMES:
                yield piece
                piece, made = [], made + 1
        if made == PIECES_PER_VIDEO:
            break
    reader.close()
    if made == 0:
        keep = (len(piece) - 1) // 4 * 4 + 1 if piece else 0
        if keep >= 17:                      # shorter than FRAMES, still a usable 0.7 s
            yield piece[:keep]
        else:
            print(f"  skipped {path.name}: only {len(piece)} frames at {FPS} fps")


def iter_local(folder: Path):
    from PIL import ImageOps

    for path in sorted(folder.iterdir()):
        txt = path.with_suffix(".txt")
        caption = txt.read_text(encoding="utf-8").strip() if txt.exists() else DEFAULT_CAPTION
        if path.suffix.lower() in IMAGE_EXTS:
            yield [fit(ImageOps.exif_transpose(Image.open(path)))], caption
        elif path.suffix.lower() in VIDEO_EXTS:
            for piece in video_pieces(path):
                yield piece, caption


def iter_hf():
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(HF_DATASET, repo_type="dataset"))
    videos = (root / "videos.txt").read_text(encoding="utf-8").splitlines()
    prompts = (root / "prompt.txt").read_text(encoding="utf-8").splitlines()
    for video, prompt in zip(videos, prompts):
        if video.strip():
            for piece in video_pieces(root / video.strip()):
                yield piece, prompt.strip()


def jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, subsampling=0)
    return buf.getvalue()


def main():
    if WIDTH % 32 or HEIGHT % 32 or (FRAMES - 1) % 4:
        sys.exit("WIDTH and HEIGHT must be multiples of 32, FRAMES must be 4k+1.")
    if CLIPS_DIR and not Path(CLIPS_DIR).is_dir():
        sys.exit(f"No folder {CLIPS_DIR}. Create it, or set CLIPS_DIR = None for the demo set.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zips = [zipfile.ZipFile(OUT_DIR / f"shard_{i}.zip", "w", zipfile.ZIP_STORED) for i in range(NUM_SHARDS)]
    lines = [[] for _ in zips]
    count = {"clips": 0, "images": 0}
    for n, (frames, caption) in enumerate(iter_local(Path(CLIPS_DIR)) if CLIPS_DIR else iter_hf()):
        zf, out = zips[n % NUM_SHARDS], lines[n % NUM_SHARDS]
        for k, img in enumerate(frames):
            zf.writestr(f"clips/{n:05d}/{k:03d}.jpg", jpeg(img))
        out.append(json.dumps({"clip": f"clips/{n:05d}", "frames": len(frames), "caption": caption}, ensure_ascii=False))
        count["images" if len(frames) == 1 else "clips"] += 1
    for i, zf in enumerate(zips):
        zf.writestr("data.jsonl", "\n".join(lines[i]) + "\n")
        zf.close()
    if not all(lines):
        for i in range(NUM_SHARDS):
            (OUT_DIR / f"shard_{i}.zip").unlink()
        sys.exit(f"Found {sum(count.values())} clips and images, need at least one per shard ({NUM_SHARDS}).")
    print(f"{count['clips']} clips and {count['images']} images")
    for i in range(NUM_SHARDS):
        path = OUT_DIR / f"shard_{i}.zip"
        print(f"  -> {path} ({len(lines[i])} items, {path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
