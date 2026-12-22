"""Merge a PEFT LoRA adapter into the base model weights for standalone deployment.

    pip install peft transformers torch
    python merge_adapter.py adapters/eng-v1 ./Qwen3-8B-eng-v1

The merged model can be loaded by vLLM directly (no PEFT at inference time):
    model_source = "/path/to/Qwen3-8B-eng-v1"
in scripts/serve_module.py of the inference job.
"""
import argparse
import sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir", help="folder from export_peft.py")
    ap.add_argument("output_dir", help="where to save the merged model")
    ap.add_argument("--model-class", default="auto", choices=["auto", "causal_lm", "image_text_to_text"],
                    help="must match MODEL_CLASS the job trained with; auto = by the adapter's tensor names")
    ap.add_argument("--base", default=None,
                    help="override base model id (read from adapter_config.json if absent)")
    args = ap.parse_args()

    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        import torch
    except ImportError:
        sys.exit("pip install peft transformers torch")

    from peft import PeftConfig
    cfg = PeftConfig.from_pretrained(args.adapter_dir)
    base_id = args.base or cfg.base_model_name_or_path
    print(f"[merge] base: {base_id}")
    print(f"[merge] adapter: {args.adapter_dir}")

    kind = args.model_class
    if kind == "auto":
        from safetensors import safe_open
        with safe_open(f"{args.adapter_dir}/adapter_model.safetensors", "pt") as f:
            kind = "image_text_to_text" if any(".language_model." in k for k in f.keys()) else "causal_lm"
    print(f"[merge] model class: {kind}")
    loader = {"causal_lm": AutoModelForCausalLM, "image_text_to_text": AutoModelForImageTextToText}[kind]
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    base = loader.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    merged = model.merge_and_unload()

    merged.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[merge] saved → {args.output_dir}")
    print(f"[merge] set model_source = '{args.output_dir}' in the inference job's serve_module.py")

if __name__ == "__main__":
    main()
