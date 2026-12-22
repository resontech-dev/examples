"""Turn the job's GLOBAL_MODEL.pt into a PEFT adapter folder (adapter_config.json + adapter_model.safetensors).

    pip install torch peft safetensors
    python export_peft.py GLOBAL_MODEL.pt adapters/eng-v1

Rank, target modules and the layer range are read from the tensors themselves,
so the folder matches whatever TARGET_MODULES / LAYERS the job trained with.
LORA_ALPHA is not stored in the weights. Without --alpha it is taken as 2 x rank, the rule in
scripts/model_def.py; pass --alpha if the job used another value. A wrong alpha raises no error,
the adapter just acts stronger or weaker than it was trained.

Serve the folder as an adapter next to the base (a multi-LoRA vLLM job), or
merge it into the weights: python merge_adapter.py adapters/eng-v1 ./Qwen3-8B-eng-v1
"""
import argparse
import re
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("global_model")
    ap.add_argument("out_dir")
    ap.add_argument("--base", default="Qwen/Qwen3-8B", help="BASE_MODEL from model_def.py")
    ap.add_argument("--alpha", type=int, default=None, help="LORA_ALPHA from model_def.py (default: 2 x rank)")
    args = ap.parse_args()

    state = torch.load(args.global_model, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = {k: torch.as_tensor(v).contiguous() for k, v in state.items()}
    lora_a = {k: v for k, v in state.items() if "lora_A" in k}
    if not lora_a:
        raise SystemExit(f"{args.global_model} holds no LoRA weights")
    rank = next(iter(lora_a.values())).shape[0]
    alpha = 2 * rank if args.alpha is None else args.alpha
    targets = sorted({k.split(".lora_A")[0].rsplit(".", 1)[-1] for k in lora_a})
    layers = sorted({int(m.group(1)) for k in lora_a for m in [re.search(r"\.layers\.(\d+)\.", k)] if m})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=alpha, lora_dropout=0.05, bias="none",
        target_modules=targets, layers_to_transform=layers or None, base_model_name_or_path=args.base,
    ).save_pretrained(out)
    save_file(state, str(out / "adapter_model.safetensors"))
    span = f"layers {layers[0]}-{layers[-1]} ({len(layers)})" if layers else "layers: not found in tensor names"
    print(f"rank {rank}, alpha {alpha}, targets {targets}, {span}")
    print(f"{len(state)} tensors -> {out}")


if __name__ == "__main__":
    main()
