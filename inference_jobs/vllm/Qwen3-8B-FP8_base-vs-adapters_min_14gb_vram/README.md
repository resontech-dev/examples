# Stock Qwen3-8B FP8 and its fine-tuned adapters, one endpoint

Serves the official `Qwen/Qwen3-8B-FP8` and, on the same weights, the LoRA adapters of
[`training/nvflare/Qwen3-8B_engineering-calc_qlora`](../../../training/nvflare/Qwen3-8B_engineering-calc_qlora/):

| Model id | What answers |
|---|---|
| `assistant` | the stock model, engine settings of [`Qwen3-8B-FP8_chat_min_14gb_vram`](../Qwen3-8B-FP8_chat_min_14gb_vram/) |
| `assistant:<name>` | the same model with adapter `<name>` |

The same tests against both ids show what the adapter changed, with the card, context, KV cache and
sampling held equal.

Status: booted 2026-12-22 on one RTX 5070 Ti 16 GB (dev), 13.4 GB in use, `assistant:skill` loaded
from the training job's 333 MB `GLOBAL_MODEL.pt`. First results:
`reson_inference_benchmarks/vllm/Qwen/Qwen3-8B-FP8_base-vs-adapters/1_5070_TI_16vram/README.md`.

## Steps

1. **Point the job at the adapter.** In `inference.yaml`, set `model.path` to the file in your storage.
   A leading `/` means the bucket root. A training run writes
   `/jobs/<training job>/model_out/GLOBAL_MODEL.pt`; copy the key from Storage.

   | The file | Adapters it gives |
   |---|---|
   | `GLOBAL_MODEL.pt` | one, named after the recipe its blocks match: `skill` (all 36), `early_third` (0-11), `middle_third` (12-23), `late_third` (24-35); any other range is `sft` |
   | `<name>.pt` | one, `assistant:<name>` |
   | `<anything>.zip` of several `<name>.pt` | one per file |

   The next training run of the same job overwrites `GLOBAL_MODEL.pt`. To keep each result, download it after
   the run, upload it under its own name (for example `/adapters/qwen3-8b-eng/skill.pt`), and later zip the
   ones to compare into one file.

2. **Free the card.** One 16 GB card holds one 8B job. Stop the stock FP8 job and any training on it.

3. **Deploy and check.**

   ```bash
   cp .env.example .env            # RESON_API_KEY, S3 keys
   python submit.py                # prints RESON_INFERENCE_URL and RESON_INFERENCE_API_KEY: add them to .env
   python predict.py --compare skill
   ```

   `--compare` asks both ids the same question with thinking off at temperature 0. Different answers mean
   the adapter is applied. The serve log shows `[adapters] skill from GLOBAL_MODEL.pt: rank 32, alpha 64, …`
   at the first adapter request. `/v1/models` lists only `assistant`; the adapters are there all the same.

4. **Run the tests**, from `reson_inference_benchmarks/quality`, with this job's URL and key in
   `reson_inference_benchmarks/.env` (`RESON_INFERENCE_URL`, `RESON_INFERENCE_API_KEY`):

   ```bash
   python datasets/custom/engineering_heldout/build.py      # once: the 60 problems kept out of training

   JOB=../vllm/Qwen/Qwen3-8B-FP8_base-vs-adapters/1_5070_TI_16vram
   mkdir -p $JOB                                            # run_eval.py wants it to exist
   for M in assistant assistant:skill; do
     L=${M#assistant:}; [ "$M" = assistant ] && L=base
     for D in custom/engineering_heldout custom/engineering_numeric custom/engineering_calc code/humanevalplus code/mbppplus; do
       python run_eval.py --job-dir $JOB --model $M --label $L --dataset $D --profile nothink --concurrency 4 --timeout 600
     done
     python run_eval.py --job-dir $JOB --model $M --label $L --dataset custom/engineering_heldout --profile nothink-pp0 --concurrency 4 --timeout 600
   done
   ```

   About 15 minutes per model id on a 5070 Ti.

5. **Compare item by item.**

   ```bash
   for D in custom/engineering_heldout custom/engineering_numeric custom/engineering_calc code/humanevalplus code/mbppplus; do
     python paired.py --job-dir $JOB --dataset $D --a base --b skill
   done
   python paired.py --job-dir $JOB --dataset custom/engineering_heldout --a base --b skill --profile nothink-pp0
   ```

## What each test answers

| Test | Question |
|---|---|
| `engineering_heldout` | Did it learn the task? Same kind of problem as the training set, never trained on. |
| `engineering_numeric`, `engineering_calc` | Does it carry over to problems written another way? Stock nothink: 61.4 % and 60.9 %. |
| `humanevalplus`, `mbppplus` | Did it keep general skills? SFT v1 lost 53 and won 12 on MBPP+. |
| `engineering_heldout` with `nothink-pp0` | Does it loop? Without presence_penalty, a loop shows as answers cut by max_tokens. |

The training set holds no thinking examples. To check that thinking still works, add
`--profile think` on `custom/engineering_numeric` (about 1.8 hours per model id; stock: 88.6 %).

## Memory

The engine settings match the stock job, plus LoRA: `max_lora_rank` 32 and two adapter slots on the GPU,
about 0.35 GB taken from the KV cache (the stock job has 4.65 GiB, 33,856 tokens). An adapter of a
higher rank needs `MAX_LORA_RANK` raised in `scripts/serve_module.py`. If the boot runs out of memory
while capturing CUDA graphs, set `enforce_eager=True` there.
