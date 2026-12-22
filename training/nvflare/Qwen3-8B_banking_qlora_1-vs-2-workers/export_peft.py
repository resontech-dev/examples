"""GLOBAL_MODEL.pt -> a PEFT adapter folder.

    pip install torch peft safetensors
    python export_peft.py GLOBAL_MODEL.pt adapters/banking-v1

--multimodal: the served base is the checkpoint with its vision tower (Qwen3.8-27B in vLLM). The job
trains the text model alone, where the blocks are named model.layers.N; with the tower they are
model.language_model.layers.N. An adapter with the wrong names can load without an error and change nothing.
"""
import argparse
import re
import sys
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("global_model")
    ap.add_argument("out_dir")
    ap.add_argument("--base", help="base model id to write into the adapter (default: BASE_MODEL of model_def.py)")
    ap.add_argument("--multimodal", action="store_true")
    args = ap.parse_args()
    if not args.base:
        text = (Path(__file__).resolve().parent / "scripts" / "model_def.py").read_text()
        args.base = re.search(r'^BASE_MODEL = "([^"]+)"', text, re.M).group(1)

    state = torch.load(args.global_model, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = {k: torch.as_tensor(v).contiguous() for k, v in state.items()}
    a = {k: v for k, v in state.items() if "lora_A" in k}
    if not a:
        raise SystemExit(f"{args.global_model} holds no LoRA weights")
    if not any(v.abs().sum() > 0 for k, v in state.items() if "lora_B" in k):
        raise SystemExit("every lora_B is zero: this adapter was never trained")
    if args.multimodal:
        state = {k.replace(".model.layers.", ".model.language_model.layers.", 1): v for k, v in state.items()}
    rank = next(iter(a.values())).shape[0]
    targets = sorted({k.split(".lora_A")[0].rsplit(".", 1)[-1] for k in a})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
               target_modules=targets, base_model_name_or_path=args.base).save_pretrained(out)
    save_file(state, str(out / "adapter_model.safetensors"))
    print(f"rank {rank}, alpha {2 * rank}, {len(a)} matrices adapted ({', '.join(targets)}) -> {out}")


if __name__ == "__main__":
    main()
