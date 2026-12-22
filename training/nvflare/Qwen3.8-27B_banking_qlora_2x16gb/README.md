# Qwen3.8-27B_banking_qlora_2x16gb: a 27B model fine-tuned on two 16 GB cards

[Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-unsloth-bnb-4bit) learns to route bank customer
messages on two (or more) workers with **one 16 GB card each**. The cards can be in one machine or in
different cities: they never talk to each other, only the adapter (about 218 MB) goes to the server and back.

> **Status:** the code is tested on a Mac with small models of the same architecture and through the NVFlare
> simulator (see [What is tested](#what-is-tested)). It has not run on an NVIDIA card yet: the first run is the test.
> Run [the 8B job](../Qwen3-8B_banking_qlora_1-vs-2-workers/README.md) first. It is the same code, and it is cheaper to fail there.

## How a 27B model fits

The 4-bit weights take 20 GiB: 15.2 in 64 blocks, 2.4 in the embedding, 2.4 in the output layer. A 16 GB card has 15.5.

| Technique | What it does | Price |
|---|---|---|
| 4-bit base | 54 GB of weights become 20 GiB | small loss of precision |
| Blocks parked in RAM | about half of the blocks wait in RAM; each is copied to the card when its turn comes | copying time, logged as "s of copying per batch" |
| Embedding in RAM | 2.4 GiB less on the card | none worth measuring |
| Blocks recomputed in the backward pass | keeps the activations of one block, not of 64 | about a third more computing |
| Output layer on answer tokens only | no 248k numbers for each prompt token | none |
| Federated LoRA | each worker trains on its half, the server averages | the thing the 8B job measures |
| Frozen A, equal on all workers | the average of adapters is exact | half as many trained numbers |

Two cards do not make the model fit: each holds all of it. Parking does that. The second card makes the training shorter.

## What each worker needs

| | Minimum | Note |
|---|---|---|
| GPU | 16 GB, RTX 30-series or newer | 14 GB must be free: close other programs on that card |
| RAM | 18 GB free | two workers in one machine need 36 GB free |
| Disk | 30 GB free | the model is downloaded once per worker container, 22 GB |

The job checks all three before it downloads anything and stops with the numbers if something is missing.

## Run

```bash
python build_shards.py --workers 2                 # shards/shard_0.zip, shards/shard_1.zip
```

Submit `scripts/`, `configs/`, `requirements/requirements.txt` and one shard per worker, on two workers with a
16 GB card (`rtx_5070ti` first).

Expected time after the download: roughly 15 to 30 minutes. This is an estimate from the measured speed of the 8B
job (1,071 tokens/s on an RTX 5070 Ti) scaled by model size, not a measurement.

`GLOBAL_MODEL.pt` is overwritten by the next run of the same job folder: copy a good one under another name.

## What the worker log shows

| Line | What it tells |
|---|---|
| `machine: ...` | free VRAM, RAM and disk before the start |
| `base: ...` | how many blocks are on the card and how many in RAM |
| `memory: ...` | the peak of the largest batch, blocks moved to the card after that, RAM-to-GPU speed |
| `TEST the base model: ...` | accuracy before any training |
| `round N step S: ...` | loss, examples, seconds, tokens per second |
| `TEST the averaged model after N training rounds: ...` | accuracy of the model both workers share |
| `ROUNDS {...}` | the same as data, also in `rounds.json` |

Both workers score the same averaged model on the same 200 questions, so their `TEST` lines must agree.
The fifth round trains nothing: it only tests the final model.

```bash
python compare_runs.py 27b=worker0.txt,worker1.txt            # the table for the show case
```

## Limits that keep it safe

- A round stops training after `MAX_MINUTES` (30) and sends what it has.
- 1 GiB of the card is never filled, and the process may not take more than 97 % of it.
- The largest training and test batches run once before round 0: too large a setting fails in the first minutes.
- A step with a broken loss is dropped; three in a round stop the job.
- Public data only ([Banking77](https://github.com/PolyAI-LDN/task-specific-datasets), PolyAI, CC BY 4.0), pinned by hash.

## If it fails

| Symptom | Change in `scripts/model_def.py` |
|---|---|
| out of memory in the first minutes | `RESIDENT = 12`, then `MICRO_BATCH = 1` |
| out of memory later | `MARGIN_GIB = 2.0` |
| "RAM could not be pinned" | works, slower; free some RAM |
| copying takes longer than computing | the card sits in a slow PCIe slot; `MICRO_BATCH = 4` hides more of it |
| loss jumps or grows | `LR = 1e-4` |

## What the show case may say

- "A 27B model was fine-tuned on two 16 GB gaming cards, and the data of each worker stayed on it": yes, once it ran.
- "Accuracy rose from X to Y": yes, with the two `TEST` lines and the p-value from `compare_runs.py`.
- "Two cards are twice as fast": only with the ratio from the 8B job.
- "As good as training on one big card": not from this job. Nothing here ran the 27B on one big card.

## The adapter afterwards

```bash
python export_peft.py GLOBAL_MODEL.pt adapters/banking-27b --multimodal
```

`--multimodal` is needed when the served base keeps its vision tower, as Qwen3.8-27B in vLLM does. Without it the
adapter loads and changes nothing: checked on the small model, 0 of 150 matrices landed.

## What is tested

All of it on a Mac (M4 Pro), 2026-12-21, with the versions pinned in `requirements.txt`, torch 2.7.1 and NVFlare 2.9.1:

| Check | Result |
|---|---|
| Training math with blocks in RAM against an ordinary load, Qwen3.5-0.8B (the 27B's architecture) and Qwen3-0.6B | every gradient identical (300 and 392 tensors) |
| Two real blocks of the 27B checkpoint | load and compute; bf16 changes none of the weights |
| Whole job in the NVFlare simulator, 1 and 2 workers, Qwen3-0.6B | runs to the end; both workers score the averaged model identically |
| Exact-match score against real greedy decoding | agree |
| Export for a base with a vision tower | 150 of 150 matrices land, answers change |
| NVIDIA-only code (memory measuring, machine check) | runs against a simulated card, never on a real one |

The learning rehearsal: Qwen3-0.6B, 308 examples, 100 test questions, one run each.

| | Before | After |
|---|---|---|
| 1 worker | 14 % | 48 % |
| 2 workers | 14 % | 51 % |
| 2 workers, A trained and different on each worker at the start (as in the older LoRA jobs) | 14 % | 49 % |

The method learns. The three results cannot be told apart on 100 questions (p = 0.7 and above), so the rehearsal does
not show that splitting costs accuracy, nor that the frozen A helps. The 8B job has 1,000 questions for that.
Not tested anywhere: speed and peak memory on a 16 GB card, and what this training does to a 27B.
