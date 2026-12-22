"""Show where a LoRA adapter can attach in any Hugging Face causal LM, without downloading weights.

    pip install transformers accelerate
    python inspect_modules.py Qwen/Qwen3-8B
    python inspect_modules.py google/gemma-4-12b-it

Prints the number of blocks, the Linear layers inside them (name: count, shape)
and what each preset of scripts/chat_lora_utils.py resolves to for this model. Only config.json is
fetched; the model is built empty. Use the names it prints for TARGET_MODULES
when a preset does not fit (other families name their projections differently,
and hybrid or MoE models have layers the presets do not cover).
"""
import sys

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, "scripts")
from chat_lora_utils import PRESETS  # noqa: E402


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cfg = AutoConfig.from_pretrained(sys.argv[1])
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg)
    found = {}
    for name, mod in model.named_modules():
        if "visual" in name or "vision" in name:
            continue
        if isinstance(mod, torch.nn.Linear) and (".layers." in name or ".h." in name):
            suffix = name.rsplit(".", 1)[-1]
            count, shape, params = found.get(suffix, (0, None, 0))
            found[suffix] = (count + 1, (mod.out_features, mod.in_features), params + mod.weight.numel())
    total = sum(p.numel() for p in model.parameters())
    tcfg = getattr(cfg, "text_config", cfg)
    print(f"{sys.argv[1]}: {getattr(tcfg, 'num_hidden_layers', '?')} blocks, "
          f"hidden {getattr(tcfg, 'hidden_size', '?')}, {total / 1e9:.2f}B parameters")
    kinds = getattr(tcfg, "layer_types", None)
    if kinds:
        print("block kinds:", {k: kinds.count(k) for k in sorted(set(kinds))})
    print(f"weights: ~{total * 2 / 2**30:.0f} GiB in bf16, ~{total * 0.56 / 2**30:.0f} GiB in 4-bit (NF4)")
    print("\nLinear layers inside the blocks:")
    for suffix, (count, shape, params) in sorted(found.items(), key=lambda kv: -kv[1][2]):
        print(f"  {suffix:<22} x{count:<4} out x in = {shape[0]} x {shape[1]}   {params / 1e9:.2f}B")
    print("\npresets:")
    for preset, names in PRESETS.items():
        got = [n for n in names if n in found]
        print(f"  {preset:<13} {got if got else 'MATCHES NOTHING: name the modules by hand'}")


if __name__ == "__main__":
    main()
