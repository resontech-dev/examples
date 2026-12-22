"""Turn the job's GLOBAL_MODEL.pt into a PEFT adapter folder that vLLM can serve.

    pip install torch peft safetensors
    python export_peft.py GLOBAL_MODEL.pt adapters/text2cad-v1

Upload the resulting folder (adapter_config.json + adapter_model.safetensors)
under the `dynamic_lora_loading_path` of a multi-LoRA inference job and call it
with `"model": "text2cad-v1"`.

Rank and target modules are read from the weights. Alpha is not stored in
them: pass --alpha if you changed LORA_ALPHA in model_def.py (default 32).
"""
import argparse
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("global_model")
    ap.add_argument("out_dir")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--alpha", type=int, default=32)
    args = ap.parse_args()

    state = torch.load(args.global_model, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = {k: torch.as_tensor(v).contiguous() for k, v in state.items()}
    lora_a = {k: v for k, v in state.items() if "lora_A" in k}
    if not lora_a:
        raise SystemExit(f"{args.global_model} holds no LoRA weights")
    rank = next(iter(lora_a.values())).shape[0]
    targets = sorted({k.split(".lora_A")[0].rsplit(".", 1)[-1] for k in lora_a})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=args.alpha, lora_dropout=0.05,
        bias="none", target_modules=targets, base_model_name_or_path=args.base,
    ).save_pretrained(out)
    save_file(state, str(out / "adapter_model.safetensors"))
    print(f"rank {rank}, alpha {args.alpha}, targets {targets}, {len(state)} tensors -> {out}")


if __name__ == "__main__":
    main()
