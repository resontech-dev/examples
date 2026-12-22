"""Run a training job folder on your own GPU, without the platform and without NVFlare.

Unpacks the job's shards, calls its fl_train_model round by round exactly as the
worker does, averages the shards' weights and writes GLOBAL_MODEL.pt in the
format the inference jobs load. Use it to check a job on your card before you
submit it, or simply to train at home.

    cd ZONOS3-Mini_voice_lora
    pip install -r requirements/requirements.txt
    python build_shards.py
    python ../run_local.py                       # rounds and epochs from configs/
    python ../run_local.py --rounds 2 --epochs 1 --batch-size 4

Works with every job here that has scripts/model_def.py with fl_train_model.
Several shards are trained one after another on the same card, and the model is
reloaded for each: that checks the averaging, it does not save time. Stop with
Ctrl+C: the last finished round is already on disk, and --resume continues from
it.
"""
import argparse
import gc
import importlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import torch


def load_configs(job: Path) -> dict:
    client = json.loads((job / "configs/config_fed_client.json").read_text())
    server = json.loads((job / "configs/config_fed_server.json").read_text())
    args = client["executors"][0]["executor"]["args"]
    return {
        "module": args.get("adapter_module", "model_def"),
        "train_fn": args.get("train_fn", "fl_train_model"),
        "local_epochs": args["local_epochs"],
        "batch_size": args["batch_size"],
        "learning_rate": args["learning_rate"],
        "rounds": server["workflows"][0]["args"]["num_rounds"],
    }


def average(results: list) -> dict:
    """Mean of each tensor over the shards that sent it, weighted by their sample counts."""
    total, weight = {}, {}
    for r in results:
        n = float(r.get("samples") or 1)
        for k, v in r["weights"].items():
            v = torch.as_tensor(v)
            if not v.is_floating_point():
                total[k], weight[k] = v, None
                continue
            total[k] = total.get(k, 0) + v.double() * n
            weight[k] = weight.get(k, 0.0) + n
    return {k: v if weight[k] is None else (v / weight[k]).float() for k, v in total.items()}


def forget(scripts: Path):
    """Empty the adapter's caches. On the platform every site has its own process."""
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).parent == scripts and isinstance(getattr(module, "_CACHE", None), dict):
            module._CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", nargs="?", type=Path, default=Path("."), help="job folder (default: the current one)")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--out", type=Path, help="default: <job>/local_run")
    ap.add_argument("--keep-rounds", action="store_true", help="also write round_1.pt, round_2.pt, ... to compare")
    ap.add_argument("--resume", action="store_true", help="start from <out>/GLOBAL_MODEL.pt")
    a = ap.parse_args()

    job = a.job.resolve()
    out = (a.out or job / "local_run").resolve()
    cfg = load_configs(job)
    shards = sorted((job / "shards").glob("shard_*.zip"))
    if not shards:
        sys.exit(f"No shards in {job / 'shards'}. Build them first, see the job's README.")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"{torch.cuda.get_device_name(0)}, {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
    else:
        print("No CUDA device: this will run on the CPU and take very long.")

    data = []
    for shard in shards:
        root = out / "data" / shard.stem
        stamp = root / ".built"
        if not stamp.exists() or stamp.read_text() != str(shard.stat().st_mtime_ns):
            if root.exists():
                shutil.rmtree(root)
            root.mkdir(parents=True)
            with zipfile.ZipFile(shard) as zf:
                zf.extractall(root)
            stamp.write_text(str(shard.stat().st_mtime_ns))
        data.append((shard.stem, root))
    # Per-job caches (encoded audio, latents) are named after JOB_ID: tie it to the shards.
    job_id = "local_" + "_".join(str(s.stat().st_mtime_ns)[-10:] for s in shards)

    sys.path.insert(0, str(job / "scripts"))
    train = getattr(importlib.import_module(cfg["module"]), cfg["train_fn"])

    model_file = out / "GLOBAL_MODEL.pt"
    weights = {}
    if a.resume:
        weights = torch.load(model_file, map_location="cpu", weights_only=True)["model"]
        print(f"resumed from {model_file}")

    rounds = a.rounds or cfg["rounds"]
    for rnd in range(rounds):
        t0, results = time.time(), []
        for site, root in data:
            if len(data) > 1:
                forget(job / "scripts")
            results.append(train(
                {
                    "dataset": {"data_root": str(root)},
                    "env": {
                        "SITE_NAME": site, "JOB_ID": job_id, "CURRENT_ROUND": rnd,
                        "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
                        "local_epochs": a.epochs or cfg["local_epochs"],
                        "batch_size": a.batch_size or cfg["batch_size"],
                        "learning_rate": a.lr or cfg["learning_rate"],
                    },
                    "initial_weights": weights,
                },
                out_dir=str(out / site / f"round_{rnd}"),
                logger=lambda ev, site=site: print(f"  [{site}] {ev.get('msg', ev) if isinstance(ev, dict) else ev}", flush=True),
            ))
        weights = average(results)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": weights}, model_file)
        if a.keep_rounds:
            shutil.copyfile(model_file, out / f"round_{rnd + 1}.pt")
        line = f"round {rnd + 1}/{rounds}: {time.time() - t0:.0f} s"
        if torch.cuda.is_available():
            line += f", peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GB"
        print(line, flush=True)
    print(f"\n{model_file} ({model_file.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
