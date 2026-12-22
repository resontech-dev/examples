"""One request, several models, the parts side by side.

Asks every model for a CadQuery script, runs it, renders the solid and checks
its volume against the company standard (when the request names or describes a
catalogue part). Opens `demo_out/index.html`.

    pip install cadquery
    export RESON_INFERENCE_URL=https://.../v1  RESON_INFERENCE_API_KEY=...
    python demo.py "RF-80-6M6" --model qwen-7b --model qwen-7b:text2cad-v1

    # add an answer from any other model, saved to a file:
    python demo.py "RF-80-6M6" --model qwen-7b:text2cad-v1 --file other-model=answer.py

    # the standard part for comparison, when the request has no code in it:
    python demo.py "Фланець 80 мм на 6 болтів M6" --expect RF-80-6M6 --model ...

Generated code is executed: run this where that is acceptable.
"""
import argparse
import html
import os
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

from build_shards_catalog import SYSTEM_PROMPT, reference_script
from eval_cad import ask, strip_fences

HERE = Path(__file__).resolve().parent
OUT = HERE / "demo_out"

# Runs one script, prints the volume and writes an SVG view of the last solid.
RUNNER = r"""
import sys, cadquery as cq
ns = {}
exec(compile(open(sys.argv[1]).read(), "generated", "exec"), ns)
shapes = [v for v in ns.values() if isinstance(v, (cq.Workplane, cq.Assembly, cq.Shape))]
obj = shapes[-1]
if isinstance(obj, cq.Assembly):
    obj = obj.toCompound()
if isinstance(obj, cq.Workplane):
    obj = obj.combine().val() if len(obj.vals()) > 1 else obj.val()
print("VOLUME", obj.Volume())
cq.exporters.export(cq.Workplane("XY").add(obj), sys.argv[2], opt={
    "width": 520, "height": 380, "marginLeft": 20, "marginTop": 20,
    "projectionDir": (-1.0, 1.2, 0.9), "showAxes": False, "showHidden": False,
    "strokeColor": (40, 40, 40),
})
"""


def build(code: str, svg: Path, timeout: int = 90):
    """(volume, error): run the script, render it to `svg`."""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "part.py"
        script.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-c", RUNNER, str(script), str(svg)],
                               capture_output=True, text=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            return None, "timed out"
    for line in p.stdout.splitlines():
        if line.startswith("VOLUME "):
            return float(line.split()[1]), None
    err = (p.stderr.strip().splitlines() or ["no solid produced"])[-1]
    return None, err


def card(name, code, volume, error, svg, ref_volume, seconds):
    if error:
        badge, cls = f"does not run: {error}", "bad"
    elif ref_volume is None:
        badge, cls = f"runs · {volume:,.0f} mm³", "ok"
    elif abs(volume - ref_volume) <= 0.01 * ref_volume:
        badge, cls = f"matches the standard · {volume:,.0f} mm³", "ok"
    else:
        badge, cls = f"runs, wrong part · {volume:,.0f} mm³, standard {ref_volume:,.0f}", "warn"
    picture = svg.read_text(encoding="utf-8") if svg.exists() and not error else '<div class="none">no part</div>'
    took = f" · {seconds:.1f} s" if seconds else ""
    return (f'<section><h2>{html.escape(name)}<small>{took}</small></h2>'
            f'<p class="badge {cls}">{html.escape(badge)}</p><div class="view">{picture}</div>'
            f'<pre>{html.escape(code)}</pre></section>')


PAGE = """<!doctype html><meta charset="utf-8"><title>Text to CAD</title>
<style>
body{{font:15px/1.45 -apple-system,Segoe UI,sans-serif;margin:24px;background:#f6f6f4;color:#1c1c1c}}
h1{{font-size:22px;margin:0 0 4px}} .req{{font-size:18px;margin:0 0 20px;color:#444}}
main{{display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:16px}}
section{{background:#fff;border:1px solid #ddd;border-radius:10px;padding:16px;min-width:0}}
h2{{font-size:16px;margin:0 0 8px}} small{{font-weight:400;color:#888}}
.badge{{display:inline-block;margin:0 0 10px;padding:4px 10px;border-radius:999px;font-weight:600}}
.ok{{background:#dff3e3;color:#17642a}} .warn{{background:#fdebc8;color:#7a5200}} .bad{{background:#fbdcdc;color:#8f1d1d}}
.view{{height:300px;display:flex;align-items:center;justify-content:center}}
.view svg{{max-width:100%;max-height:300px}} .none{{color:#aaa}}
pre{{font:12px/1.4 ui-monospace,Menlo,monospace;background:#f3f3f1;padding:10px;border-radius:6px;overflow:auto;max-height:340px;margin:10px 0 0}}
</style>
<h1>Text to CAD: one request, {cols} answers</h1><p class="req">{request}</p><main>{cards}</main>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--model", action="append", default=[], help="model id on the endpoint; repeatable")
    ap.add_argument("--file", action="append", default=[], metavar="NAME=PATH",
                    help="a script saved from another model; repeatable")
    ap.add_argument("--expect", help="catalogue code of the standard part, if the request does not contain one")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    if not args.model and not args.file:
        ap.error("give at least one --model or --file")

    OUT.mkdir(exist_ok=True)
    reference = reference_script(args.expect or args.request)
    ref_volume = build(reference, OUT / "standard.svg")[0] if reference else None

    answers = []
    url, key = os.environ.get("RESON_INFERENCE_URL", ""), os.environ.get("RESON_INFERENCE_API_KEY", "")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": args.request}]
    for model in args.model:
        start = time.time()
        code = strip_fences(ask(url, key, model, messages, args.max_tokens))
        answers.append((model, code, time.time() - start))
    for item in args.file:
        name, _, path = item.partition("=")
        answers.append((name, strip_fences(Path(path).read_text(encoding="utf-8")), 0))

    cards = []
    for i, (name, code, seconds) in enumerate(answers):
        svg = OUT / f"answer_{i}.svg"
        svg.unlink(missing_ok=True)
        volume, error = build(code, svg)
        cards.append(card(name, code, volume, error, svg, ref_volume, seconds))
        print(f"{name}: {'ERROR ' + error if error else f'{volume:,.0f} mm3'}"
              + (f" (standard {ref_volume:,.0f})" if ref_volume else ""))

    page = OUT / "index.html"
    page.write_text(PAGE.format(cols=len(cards), request=html.escape(args.request), cards="".join(cards)),
                    encoding="utf-8")
    print(f"-> {page}")
    if not args.no_open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
