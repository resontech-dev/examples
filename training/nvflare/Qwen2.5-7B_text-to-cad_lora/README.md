# Qwen2.5-7B_text-to-cad_lora — describe a part, get the CAD script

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

Two ways to submit in the dashboard:

- **One file.** Upload `one_file/model_def.py` and the shard zips in the new
  job wizard. It writes the executor, the persistor and the configs; rounds
  come from the form. Paste `requirements/requirements.txt` into the
  packages field. To change a setting without editing the file, add it as an
  extra hyperparameter in lower case (`max_steps_per_round`, `lora_rank`,
  `base_model`, ...). The form's batch size and learning rate are capped at
  2 and 2e-4 in the file.
- **The folder.** "Submit existing" with `scripts/`, `configs/`,
  `requirements/` and `shards/*.zip`. Rounds live in
  `configs/config_fed_server.json`.

Defaults: 4 rounds, 100 optimizer steps per worker per round
(`MAX_STEPS_PER_ROUND`), LR 2e-4 constant, rank 16, alpha 32. With one
worker that is 400 steps of 16 examples, about 6,400 examples seen: sized
for the catalogue shards below. For the full public set raise both.

## Teach it your own parts standard

`build_shards_catalog.py` builds a different training set: a company
catalogue (`RT-STD`, invented for this example) with part codes, sizing
rules and lookup tables that no general model knows. After tuning,
`RF-80-6M6` or "фланець 80 мм на 6 болтів M6" becomes the exact standard
part in the house script style.

```bash
pip install datasets cadquery
python build_shards_catalog.py --check     # --check builds every part first
```

It writes `shards/shard_*.zip` (889 parts, about 4,400 requests in Ukrainian
and English, 1,000 of them general CAD pairs) and `shards/eval_catalog.jsonl`
with 40 parts that are never trained on. Replace the five part families in
the script with your own catalogue.

`demo.py` shows the result for one request: it asks each model, runs the
scripts, checks the volume against the standard and opens a page with the
parts side by side.

```bash
python demo.py "RF-80-6M6" --model qwen-7b --model qwen-7b:text2cad-v1
python demo.py "Фланець 80 мм на 6 болтів M6" --model qwen-7b:text2cad-v1 --file other-model=answer.py
```

## Serve the adapter

```bash
pip install torch peft safetensors
python export_peft.py GLOBAL_MODEL.pt adapters/text2cad-v1
```

Upload `adapters/text2cad-v1/` under the `dynamic_lora_loading_path` of
`inference_jobs/vllm/Qwen2.5-7B_multi_lora_min_10gb_vram` and request it with
`"model": "qwen-7b:text2cad-v1"` (base id, colon, adapter folder). That job
serves the AWQ build of the same base and accepts ranks up to 32.

## Measure it

```bash
pip install cadquery
python eval_cad.py --model qwen-7b                   # base model
python eval_cad.py --model qwen-7b:text2cad-v1       # base + adapter
python eval_cad.py --model qwen-7b:text2cad-v1 --eval-file shards/eval_catalog.jsonl
```

`runs` is the share of scripts that execute, `matches` the share whose
volume is within 5 % of the reference part. Point the same script at a large
API model to see how close the tuned 7B gets. It executes generated code, so
run it in a throwaway container.
