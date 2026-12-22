"""Write a caption next to every training image with a local vision model.

A LoRA learns whatever the captions leave out. So a style caption describes what
is in the picture and says nothing about how it is drawn, and a caption for a
person, a pet or a product names it with the trigger word and describes only
what changes: pose, place, light. The trigger word is added for you.

    pip install -r requirements/requirements.txt torchvision
    python caption_images.py --trigger narbut_style                    # a style
    python caption_images.py --trigger sks_cat --subject "a ginger cat"   # one subject
    python caption_images.py --trigger narbut_style --long             # FLUX 3: full descriptions

Existing .txt files are kept unless you add --overwrite. Read the captions
afterwards and fix what is wrong: with 20-40 images that takes ten minutes and
decides more than any training setting. Needs about 10 GB of VRAM with the
default model; --model Qwen/Qwen3-VL-2B-Instruct needs about 6 GB (estimates).
"""
import argparse
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

STYLE = (
    "Write a caption for this picture: {length} Say who or what is shown, what they do, where, and how the "
    "picture is composed. Name only what you can see. Do not mention the art style, medium, technique, artist, "
    "period, colours of the paper, or any text and signatures. Answer with the caption only, without 'The image shows'."
)
SUBJECT = (
    "Write a caption for this picture: {length} The main subject is {subject}; call it exactly \"{trigger}\" and do "
    "not describe its permanent looks. Describe its pose and action, the surroundings, the light and the camera "
    "angle. Name only what you can see. Answer with the caption only, without 'The image shows'."
)
SHORT, LONG = "one or two plain sentences.", "a paragraph of four to six plain sentences."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=Path("my_images"))
    ap.add_argument("--trigger", required=True, help="a made-up word the model does not know, e.g. mystyle")
    ap.add_argument("--subject", help="what the trigger is, e.g. \"a ginger cat\"; leave out for a style")
    ap.add_argument("--long", action="store_true", help="full scene descriptions")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    a = ap.parse_args()

    images = [p for p in sorted(a.images.iterdir()) if p.suffix.lower() in EXTS]
    todo = [p for p in images if a.overwrite or not p.with_suffix(".txt").exists()]
    print(f"{len(images)} images, {len(todo)} to caption")
    if not todo:
        return

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cuda = torch.cuda.is_available()
    processor = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda" if cuda else "cpu",
    ).eval()
    length = LONG if a.long else SHORT
    ask = (SUBJECT if a.subject else STYLE).format(length=length, subject=a.subject, trigger=a.trigger)

    for path in todo:
        image = Image.open(path).convert("RGB")
        image.thumbnail((768, 768))
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": ask}]}],
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=320 if a.long else 120, do_sample=False)
        caption = processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        caption = " ".join(caption.split()).strip("\"' ")
        if a.trigger not in caption:
            caption = f"{a.trigger}. {caption}" if a.subject is None else f"{a.trigger}, {caption}"
        path.with_suffix(".txt").write_text(caption + "\n", encoding="utf-8")
        print(f"{path.name}: {caption}", flush=True)


if __name__ == "__main__":
    main()
