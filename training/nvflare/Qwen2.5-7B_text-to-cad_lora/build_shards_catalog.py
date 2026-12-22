"""Build shards that teach a model a company's own parts standard.

The public text -> CadQuery set teaches general CAD. This one teaches what no
general model can know: a house catalogue ("RT-STD", invented for this example)
with part codes, sizing rules and lookup tables. After tuning, the model turns
`RF-80-6M6` or "фланець 80 мм на 6 болтів M6" into the exact standard part, in
the house script style. Replace the families below with your own catalogue.

Families:
    RF-<D>-<N>M<d>     flange            RF-80-6M6
    RB-<L>x<W>-<t>     L-bracket         RB-60x30-4
    RS-<OD>-<ID>-<H>   spacer            RS-20-10-5
    RP-<L>x<W>-M<d>    mounting plate    RP-120x80-M5
    RH-M<d>-<H>        hex standoff      RH-M4-20

Every part gets several requests: by code and by description, in Ukrainian and
English. Whole parts are held out for `eval_catalog.jsonl`, so the score shows
whether the model learned the rules, not the examples.

Usage:
    python build_shards_catalog.py            # writes shards/ and eval_catalog.jsonl
    python build_shards_catalog.py --check    # also builds every part (needs cadquery)
"""
import argparse
import json
import os
import random
import re
import sys
import tempfile
import zipfile
from pathlib import Path

# ── config ──────────────────────────────────────────────────────────────────
NUM_SHARDS = 1                         # one per worker
REQUESTS_PER_PART = 4                  # 2 by code + 2 by description
EVAL_PARTS = 40                        # parts never seen in training
PUBLIC_EXAMPLES = 1000                 # general CAD pairs mixed in (0 = catalogue only)
SEED = 0
SYSTEM_PROMPT = (
    "You are the CAD engineer of ResonTech. Parts follow the company standard RT-STD. "
    "Write the complete CadQuery Python script for the requested part. Output only the code."
)
OUT_DIR = Path(__file__).resolve().parent / "shards"
# ────────────────────────────────────────────────────────────────────────────

CLEARANCE = {3: 3.4, 4: 4.5, 5: 5.5, 6: 6.6, 8: 9.0}     # RT-STD table 1: clearance hole
TAP_DRILL = {3: 2.5, 4: 3.3, 5: 4.2, 6: 5.0, 8: 6.8}     # RT-STD table 2: tap drill


def n(x) -> str:
    """Numbers as the house style writes them: always a float literal."""
    return repr(round(float(x), 2))


def flange(D, N, d):
    code = f"RF-{D}-{N}M{d}"
    script = f'''# RT-STD part {code}: flange
import cadquery as cq

OUTER_D = {n(D)}
THICKNESS = {n(max(6, D / 10))}       # RT-STD: D / 10, at least 6
BORE_D = {n(0.4 * D)}          # RT-STD: 0.4 x D
BOLT_CIRCLE_D = {n(0.75 * D)}   # RT-STD: 0.75 x D
HOLE_D = {n(CLEARANCE[d])}          # M{d} clearance, table 1
HOLES = {N}

result = (
    cq.Workplane("XY")
    .circle(OUTER_D / 2).extrude(THICKNESS)
    .faces(">Z").edges().chamfer(1.0)
    .faces(">Z").workplane().hole(BORE_D)
    .faces(">Z").workplane()
    .polarArray(BOLT_CIRCLE_D / 2, 0, 360, HOLES).hole(HOLE_D)
)
cq.exporters.export(result, "{code}.step")
'''
    described = [
        f"Фланець діаметром {D} мм, {N} отворів під M{d}",
        f"Потрібен фланець {D} мм на {N} болтів M{d}",
        f"Flange, {D} mm outer diameter, {N} x M{d} bolts",
        f"Round flange {D} mm with {N} M{d} bolt holes",
    ]
    return code, script, described


def bracket(L, W, t):
    code = f"RB-{L}x{W}-{t}"
    d = 4 if W < 30 else 5
    script = f'''# RT-STD part {code}: L-bracket
import cadquery as cq

LEG = {n(L)}
WIDTH = {n(W)}
THICKNESS = {n(t)}
HOLE_D = {n(CLEARANCE[d])}          # M{d} clearance, table 1 (M4 under 30 wide, else M5)
HOLE_POS = {n((L + t) / 2)}       # RT-STD: (leg + thickness) / 2 from the corner

base = cq.Workplane("XY").box(LEG, WIDTH, THICKNESS, centered=False)
wall = cq.Workplane("XY").box(THICKNESS, WIDTH, LEG, centered=False)
base_hole = cq.Workplane("XY").center(HOLE_POS, WIDTH / 2).circle(HOLE_D / 2).extrude(THICKNESS)
wall_hole = cq.Workplane("YZ").center(WIDTH / 2, HOLE_POS).circle(HOLE_D / 2).extrude(THICKNESS)

result = base.union(wall).cut(base_hole).cut(wall_hole)
cq.exporters.export(result, "{code}.step")
'''
    described = [
        f"Кутник {L} мм, ширина {W} мм, товщина {t} мм",
        f"Потрібен монтажний кутник: полиці {L} мм, ширина {W}, товщина {t}",
        f"L-bracket with {L} mm legs, {W} mm wide, {t} mm thick",
        f"Angle bracket {L} x {W} mm, {t} mm sheet",
    ]
    return code, script, described


def spacer(OD, ID, H):
    code = f"RS-{OD}-{ID}-{H}"
    script = f'''# RT-STD part {code}: spacer
import cadquery as cq

OUTER_D = {n(OD)}
INNER_D = {n(ID)}
HEIGHT = {n(H)}
CHAMFER = 0.5         # RT-STD: all round edges

result = (
    cq.Workplane("XY")
    .circle(OUTER_D / 2).circle(INNER_D / 2).extrude(HEIGHT)
    .edges("%CIRCLE").chamfer(CHAMFER)
)
cq.exporters.export(result, "{code}.step")
'''
    described = [
        f"Проставка: зовнішній діаметр {OD} мм, внутрішній {ID} мм, висота {H} мм",
        f"Потрібна втулка-проставка {OD} на {ID}, висота {H} мм",
        f"Spacer {OD} mm OD, {ID} mm ID, {H} mm tall",
        f"Ring spacer, outer {OD} mm, bore {ID} mm, height {H} mm",
    ]
    return code, script, described


def plate(L, W, d):
    code = f"RP-{L}x{W}-M{d}"
    script = f'''# RT-STD part {code}: mounting plate
import cadquery as cq

LENGTH = {n(L)}
WIDTH = {n(W)}
THICKNESS = {n(3 if L <= 100 else 5)}       # RT-STD: 3 up to 100 long, else 5
INSET = {n(2 * d)}          # RT-STD: 2 x screw size, also the corner radius
HOLE_D = {n(CLEARANCE[d])}          # M{d} clearance, table 1

result = (
    cq.Workplane("XY")
    .box(LENGTH, WIDTH, THICKNESS)
    .edges("|Z").fillet(INSET)
    .faces(">Z").workplane()
    .rect(LENGTH - 2 * INSET, WIDTH - 2 * INSET, forConstruction=True)
    .vertices().hole(HOLE_D)
    .faces(">Z").workplane().text("{code}", 5.0, -0.4)
)
cq.exporters.export(result, "{code}.step")
'''
    described = [
        f"Монтажна пластина {L} на {W} мм під гвинти M{d}",
        f"Потрібна пластина {L}x{W} мм з чотирма отворами під M{d}",
        f"Mounting plate {L} x {W} mm for M{d} screws",
        f"Base plate {L} by {W} mm, four M{d} corner holes",
    ]
    return code, script, described


def standoff(d, H):
    code = f"RH-M{d}-{H}"
    script = f'''# RT-STD part {code}: hex standoff
import cadquery as cq

HEX_D = {n(2 * d)}          # RT-STD: 2 x thread size, across corners
HEIGHT = {n(H)}
DRILL_D = {n(TAP_DRILL[d])}         # M{d} tap drill, table 2

result = (
    cq.Workplane("XY")
    .polygon(6, HEX_D).extrude(HEIGHT)
    .faces(">Z").workplane().hole(DRILL_D)
)
cq.exporters.export(result, "{code}.step")
'''
    described = [
        f"Шестигранна стійка M{d} висотою {H} мм",
        f"Потрібна стійка під різьбу M{d}, {H} мм",
        f"Hex standoff M{d}, {H} mm tall",
        f"Threaded hex spacer for M{d}, height {H} mm",
    ]
    return code, script, described


BY_CODE = [
    "{code}",
    "Зроби деталь {code}",
    "Потрібна модель {code} за нашим стандартом",
    "Згенеруй скрипт для {code}",
    "Build part {code}",
    "CadQuery script for {code}",
]

PATTERNS = [
    (re.compile(r"RF-(\d+)-(\d+)M(\d+)"), flange),
    (re.compile(r"RB-(\d+)x(\d+)-(\d+)"), bracket),
    (re.compile(r"RS-(\d+)-(\d+)-(\d+)"), spacer),
    (re.compile(r"RP-(\d+)x(\d+)-M(\d+)"), plate),
    (re.compile(r"RH-M(\d+)-(\d+)"), standoff),
]


def reference_script(text: str):
    """The standard script for the first part code found in `text`, or None."""
    for pattern, family in PATTERNS:
        m = pattern.search(text)
        if m:
            try:
                return family(*map(int, m.groups()))[1]
            except KeyError:              # screw size outside the tables
                return None
    return None


def catalogue():
    parts = []
    for D in range(40, 201, 10):
        for N in (4, 6, 8):
            for d in (4, 5, 6, 8):
                if CLEARANCE[d] <= 0.25 * D - 2.5:     # holes stay inside the rim
                    parts.append(flange(D, N, d))
    for L in range(30, 101, 10):
        for W in (20, 25, 30, 40, 50):
            for t in (3, 4, 5, 6):
                parts.append(bracket(L, W, t))
    for OD in (10, 12, 16, 20, 25, 30, 40):
        for ID in (3, 4, 5, 6, 8, 10, 12, 16, 20):
            for H in (2, 3, 5, 8, 10, 15, 20):
                if OD - ID >= 4:
                    parts.append(spacer(OD, ID, H))
    for L in range(60, 201, 20):
        for W in (40, 60, 80, 100):
            for d in (3, 4, 5, 6):
                if W <= L:
                    parts.append(plate(L, W, d))
    for d in (3, 4, 5, 6, 8):
        for H in (5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50):
            parts.append(standoff(d, H))
    return parts


def chat(request: str, script: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request},
        {"role": "assistant", "content": script},
    ]


def check(parts):
    """Run every script; fail on the first one that does not build a solid."""
    import cadquery  # noqa: F401  (fail early with a clear error)

    here = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for i, (code, script, _) in enumerate(parts, 1):
                ns = {}
                exec(compile(script, code, "exec"), ns)
                if ns["result"].val().Volume() <= 0:
                    sys.exit(f"{code}: empty solid")
                if i % 100 == 0:
                    print(f"  checked {i}/{len(parts)}", flush=True)
        finally:
            os.chdir(here)
    print(f"all {len(parts)} parts build")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="build every part with cadquery first")
    args = ap.parse_args()

    rng = random.Random(SEED)
    parts = catalogue()
    if args.check:
        check(parts)
    rng.shuffle(parts)
    eval_parts, train_parts = parts[:EVAL_PARTS], parts[EVAL_PARTS:]

    train = []
    for code, script, described in train_parts:
        requests = [t.format(code=code) for t in rng.sample(BY_CODE, REQUESTS_PER_PART // 2)]
        requests += rng.sample(described, REQUESTS_PER_PART - len(requests))
        train += [chat(r, script) for r in requests]
    catalogue_count = len(train)

    if PUBLIC_EXAMPLES:
        try:
            from build_shards_hf import load_rows, to_messages

            public = [m for m in (to_messages(r) for r in load_rows()) if m]
            rng.shuffle(public)
            train += public[:PUBLIC_EXAMPLES]
        except Exception as e:
            print(f"public set skipped ({e}); building catalogue-only shards")
    rng.shuffle(train)
    print(f"{len(parts)} parts; train {len(train)} ({catalogue_count} catalogue), eval parts {len(eval_parts)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "eval_catalog.jsonl").open("w", encoding="utf-8") as f:
        for code, script, described in eval_parts:
            for request in (code, rng.choice(described)):
                f.write(json.dumps({"messages": chat(request, script)}, ensure_ascii=False) + "\n")

    for i in range(NUM_SHARDS):
        part = train[i::NUM_SHARDS]
        zip_path = OUT_DIR / f"shard_{i}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("data.jsonl", "".join(json.dumps({"messages": m}, ensure_ascii=False) + "\n" for m in part))
        print(f"  -> {zip_path} ({len(part)} examples, {zip_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    sys.exit(main())
