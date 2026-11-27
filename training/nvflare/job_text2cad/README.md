# job_text2cad — describe a part, get the CAD script

QLoRA fine-tune of [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
to turn a plain-language description of a mechanical part into a
[CadQuery](https://github.com/CadQuery/cadquery) Python script. Run the
script and you have a solid you can export to STEP or STL.

It is also the generic chat-LoRA job of this repo: the adapter takes any
`messages` JSONL, so the same folder tunes a model for letters in a house
style, JSON extraction or tool calls. Swap the shards and, if you like,
`BASE_MODEL`.

## Why this is a good showcase

- The result is visible: a prompt becomes a 3D part.
- The metric is objective: does the script run, and is the solid the right
  size. No judge model needed.
- A general 7B model writes plausible CadQuery that often fails to execute;
  a narrow adapter is where a small model can close the gap to a large one.

## Hardware

One GPU per worker. Settings live in `scripts/model_def.py`.

| Card | Base | Mode |
|---|---|---|
| 16 GB | Qwen2.5-7B-Instruct | QLoRA 4-bit, 1024 tokens, batch 2 × 8 accumulation (default) |
| 24 GB | same, or a 14B | bf16 LoRA (`LOAD_IN_4BIT = False`) or 14B QLoRA |
| 48 GB | Qwen2.5-Coder-32B-Instruct | QLoRA, 2048 tokens |
| 80 GB+ | 32B / 70B-class | bf16 LoRA / QLoRA |

These are sizing estimates from parameter counts. The job was checked on CPU
with a small stand-in model (shard builder, answer-only loss masking, two
rounds, adapter export); it has not run on a GPU yet.

More workers: each gets its own shard and the server averages the adapters
every round, so N workers see N times the data per round. The base model is
loaded once per worker and kept in memory across rounds.

## Data

`build_shards_hf.py` pulls `ThomasTheMaker/TextToCadQuery-2` (about 99k
description → script pairs), holds out 200 for evaluation and writes
`NUM_SHARDS` zips of chat-format examples. The dataset card states no
license: fine for a demo, check before commercial use.

Your own data: set `LOCAL_JSONL` to a file with one
`{"messages": [...]}` or `{"input": "...", "output": "..."}` per line. The
last message of every example must be the assistant's answer; the loss is
computed on that answer only.

## Run

```bash
pip install datasets
python build_shards_hf.py          # NUM_SHARDS = number of workers
```

Upload the folder (`scripts/`, `configs/`, `requirements/`, `shards/*.zip`)
in the dashboard or submit it with the SDK.

Defaults: 5 rounds, 150 optimizer steps per worker per round
(`MAX_STEPS_PER_ROUND`), LR 2e-4 constant, rank 16, alpha 32. With two
workers that is 1,500 steps of 16 examples, about 24k examples seen.

## Serve the adapter

```bash
pip install torch peft safetensors
python export_peft.py GLOBAL_MODEL.pt adapters/text2cad-v1
```

Upload `adapters/text2cad-v1/` under the `dynamic_lora_loading_path` of
`inference_jobs/vllm/Qwen2.5-7B_multi_lora_min_10gb_vram` and request it with
`"model": "text2cad-v1"`. That job serves the AWQ build of the same base and
accepts ranks up to 32.

## Measure it

```bash
pip install cadquery
python eval_cad.py --model qwen-7b          # base model
python eval_cad.py --model text2cad-v1      # base + adapter
```

`runs` is the share of scripts that execute, `matches` the share whose
volume is within 5 % of the reference part. Point the same script at a large
API model to see how close the tuned 7B gets. It executes generated code, so
run it in a throwaway container.
