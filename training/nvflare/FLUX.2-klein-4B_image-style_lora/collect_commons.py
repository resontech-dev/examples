"""Collect training images with a clear licence from Wikimedia Commons.

No pictures of your own? This downloads the files of one or more Commons
categories, keeps only the licences you allow, and writes down where each file
came from. The default set is the book graphics of Heorhiy Narbut (1886-1920),
the Ukrainian artist who drew the 1918 hryvnia notes: public domain, and one
consistent hand, which is what a style LoRA needs.

    pip install pillow
    python collect_commons.py                              # the Narbut set
    python collect_commons.py --category "Ukiyo-e prints of cats" --out my_images
    python collect_commons.py --category "..." --allow-cc-by

By default only "public domain" and CC0 files are taken. With --allow-cc-by,
CC BY and CC BY-SA files are taken too: their authors must be credited, and
sources.csv has the names and links for that. A licence on a photo does not
cover the thing in the photo: a modern painting or a product design can have an
owner of its own.

Look through the folder afterwards. Delete covers, pages of text, photos of
exhibition walls and near-duplicates: 20 clean images train better than 60
mixed ones. Then run caption_images.py.

Commons limits anonymous scripts: after a burst it answers 429 and asks to wait
ten minutes. The script downloads slowly, puts refused files at the end of the
queue and waits when it has to. You can also stop it and run it again later:
files already here are skipped. Wikimedia asks scripts to name a contact, which
also raises the limit: --contact you@example.com (sent only to Wikimedia).
"""
import argparse
import csv
import html
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

API = "https://commons.wikimedia.org/w/api.php"
NARBUT = [
    "Book illustrations by Heorhiy Narbut",
    "Teremok - Narbut",
    "Nightingale by Heorhiy Narbut",
    "Ex libris by Heorhiy Narbut",
]
MAX_SIDE = 1920        # one of the thumbnail widths Commons keeps ready
PAUSE_S = 6.0          # between files
PASSES = 5             # how many times refused files are tried again
AGENT = "image-lora-dataset-builder/1.0"
MIMES = {"image/jpeg", "image/png", "image/webp", "image/tiff"}


class Busy(Exception):
    """Commons asked to come back later; args[0] is the wait in seconds."""


def fetch(url: str) -> bytes:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (429, 503):
            retry = exc.headers.get("Retry-After") or ""
            raise Busy(int(retry) if retry.isdigit() else 120) from exc
        raise


def category_files(category: str):
    """Yield (title, imageinfo) for every file of a category (subcategories are not followed)."""
    query = {
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "categorymembers", "gcmtitle": f"Category:{category}", "gcmtype": "file", "gcmlimit": 50,
        "prop": "imageinfo", "iiprop": "url|size|mime|sha1|extmetadata", "iiurlwidth": MAX_SIDE,
        "iiextmetadatafilter": "LicenseShortName|License|Artist",
    }
    cont = {}
    while True:
        data = json.loads(fetch(API + "?" + urllib.parse.urlencode({**query, **cont})))
        for page in data.get("query", {}).get("pages", []):
            if page.get("imageinfo"):
                yield page["title"], page["imageinfo"][0]
        cont = data.get("continue")
        if not cont:
            return


def licence_of(info: dict) -> tuple[str, str]:
    """(kind, name as shown on Commons); kind is free | by | other."""
    meta = info.get("extmetadata") or {}
    name = (meta.get("LicenseShortName") or {}).get("value", "").strip()
    code = (meta.get("License") or {}).get("value", "").strip().lower()
    low = name.lower()
    if low.startswith("public domain") or code.startswith("pd") or "cc0" in code or low.startswith("cc0"):
        return "free", name or code
    if re.match(r"cc by(-sa)? \d", low):
        return "by", name
    return "other", name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", action="append", help="Commons category without 'Category:'; repeat for several")
    ap.add_argument("--out", type=Path, default=Path("my_images"))
    ap.add_argument("--limit", type=int, default=60, help="stop after this many images")
    ap.add_argument("--min-side", type=int, default=500, help="skip files whose shorter side is smaller")
    ap.add_argument("--allow-cc-by", action="store_true", help="also take CC BY and CC BY-SA (credit the authors)")
    ap.add_argument("--contact", help="your e-mail or site for the User-Agent header, as Wikimedia asks")
    a = ap.parse_args()
    if a.contact:
        global AGENT
        AGENT = f"{AGENT} ({a.contact})"

    a.out.mkdir(parents=True, exist_ok=True)
    sources = a.out / "sources.csv"
    known = set()
    if sources.exists():
        with open(sources, encoding="utf-8", newline="") as f:
            known = {row["sha1"] for row in csv.DictReader(f)}
    allowed = {"free", "by"} if a.allow_cc_by else {"free"}
    skipped = {"licence": 0, "too small": 0, "not an image": 0, "already here": 0}
    queue = []
    for category in a.category or NARBUT:
        found = 0
        for title, info in category_files(category):
            found += 1
            kind, name = licence_of(info)
            if info["mime"] not in MIMES:
                skipped["not an image"] += 1
            elif kind not in allowed:
                skipped["licence"] += 1
            elif min(info["width"], info["height"]) < a.min_side:
                skipped["too small"] += 1
            elif info["sha1"] in known:
                skipped["already here"] += 1
            else:
                known.add(info["sha1"])
                queue.append((title, name, info))
        print(f"{category}: {found} files" + ("" if found else " (check the category name on commons.wikimedia.org)"))
        time.sleep(1)
    queue = queue[: a.limit]
    print(f"to download: {len(queue)}; skipped: " + (", ".join(f"{v} {k}" for k, v in skipped.items() if v) or "none"))

    taken, new_file = 0, not sources.exists() or not sources.stat().st_size
    with open(sources, "a", encoding="utf-8", newline="") as f:
        table = csv.writer(f)
        if new_file:
            table.writerow(["file", "title", "licence", "author", "page", "sha1"])
        for attempt in range(PASSES):
            refused, wait = [], 0
            for title, name, info in queue:
                time.sleep(PAUSE_S)
                try:
                    image = Image.open(io.BytesIO(fetch(info.get("thumburl") or info["url"]))).convert("RGB")
                except Busy as exc:
                    refused.append((title, name, info))
                    wait = max(wait, exc.args[0])
                    continue
                image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
                file = a.out / f"{info['sha1'][:12]}.jpg"
                image.save(file, quality=95)
                artist = ((info.get("extmetadata") or {}).get("Artist") or {}).get("value", "")
                author = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", artist)).split())
                table.writerow([file.name, title, name, author, info["descriptionurl"].split("?")[0], info["sha1"]])
                f.flush()
                taken += 1
                print(f"  {file.name}  {image.width}x{image.height}  {name}  {title}", flush=True)
            queue = refused
            if not queue or attempt == PASSES - 1:
                break
            print(f"Commons refused {len(queue)} files for now; waiting {wait} s as it asks "
                  "(or stop here and run this again later)", flush=True)
            time.sleep(wait)
    print(f"\n{taken} new images in {a.out}" + (f"; {len(queue)} still refused, run this again later" if queue else ""))
    if not any(a.out.glob("*.jpg")):
        sys.exit("Nothing collected.")
    print("Look through them, delete what does not fit, then: python caption_images.py")


if __name__ == "__main__":
    main()
