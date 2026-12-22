# Qwen3-8B_engineering-calc_qlora: domain fine-tune of a small reasoning model

QLoRA fine-tune of [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) on your own domain set
(engineering, law, support: any set of question, reasoning, answer). One NVFlare worker per
16 GB card; N workers train N shards in parallel and the server averages the adapters.

Why Qwen3-8B: it thinks (a `<think>` block it can switch off), calls tools, is Apache-2.0, fits
a 16 GB card in 4-bit, and has a measured baseline on this platform to compare against.

| Baseline, Qwen3-8B AWQ on one RTX 5070 Ti, 2026-11-10 | no thinking | thinking |
|---|---|---|
| HumanEval+ | 77.4 % | not run |
| MBPP+ | 69.8 % | not run |
| AIME 2025 (16k context, half of the answers cut off) | 21.7 % | 50.0 % |

## Run

```bash
# 1. Shards
python build_shards.py --demo                       # 12 built-in examples: pipeline check only
python build_shards.py --domain domain.jsonl --replay general.jsonl --replay-frac 0.2 --no-headings
#    no data yet? let a bigger model write it: see "Data from a bigger model" below

# 2. Submit: scripts/, configs/, requirements/requirements.txt, one shards/shard_<i>.zip per worker.
#    GPU: any 16 GB card (rtx_5070ti first).

# 3. Compare with the stock model: one endpoint serves both, no conversion by hand.
#    ../../../inference_jobs/vllm/Qwen3-8B-FP8_base-vs-adapters_min_14gb_vram (model.path = this job's GLOBAL_MODEL.pt)

# 4. To keep the adapter as a folder or merge it into the weights:
python export_peft.py GLOBAL_MODEL.pt adapters/eng-v1      # alpha = 2 x rank unless you pass --alpha
python merge_adapter.py adapters/eng-v1 ./Qwen3-8B-eng-v1
#    to serve it on a 16 GB worker (merge + FP8 on the worker host, then a vLLM job):
#    see examples_private/inference_jobs/vllm/Qwen3-8B-reasoning-sft-FP8-local-weights_chat_min_14gb_vram
```

## Data

One example per line. `reasoning` is optional:

```json
{"question": "A shaft transmits 20 kW at 1500 rpm. Find the torque.",
 "reasoning": "omega = 2*pi*1500/60 = 157.1 rad/s. T = P / omega = 20000 / 157.1.",
 "answer": "Torque is about 127 N*m."}
```

- An example **with** `reasoning` is trained as `<think>reasoning</think>answer` with thinking
  on. One **without** is trained with thinking off. A set with no reasoning at all, served
  with thinking on, is how a reasoning model stops reasoning well: keep both kinds.
- `--replay`: ordinary conversations in the base model's voice, 20 to 50 % of the mix. Without
  it every answer drifts toward the domain style. The simplest replay set is the base model's
  own answers to general prompts.
- 12 examples teach nothing. A first real run needs a few hundred; 2,000 to 5,000 is the usual
  size for a domain.
- An example longer than `MAX_LENGTH` tokens is skipped, and the log says how many.

## Data from a bigger model (distillation)

`make_distill_set.py` asks a bigger model (the teacher: any OpenAI-compatible endpoint) to write
tasks for each topic in a list and then to answer them with thinking on. The thinking block is
stored as `reasoning`, so the small model is trained to reason the way the teacher did.

```bash
export TEACHER_URL=https://<job>.predict.../v1  TEACHER_KEY=...
python make_distill_set.py --topics topics_engineering_research.txt --per-topic 5 --out domain.jsonl
python make_distill_set.py --topics topics_general.txt --per-topic 5 --out general.jsonl --no-reasoning-share 0.5
python build_shards.py --domain domain.jsonl --replay general.jsonl --replay-frac 0.2 --no-headings
```

- 60 engineering and research topics and 16 general ones are in the folder; edit the lists.
- Measured on a Qwen3.8-27B teacher, one beam problem: `--effort low` gives about 1.6k
  completion tokens, `medium` and the default about 2.7k. The tool defaults to `low` and drops
  examples above 2,200 tokens so they fit `MAX_LENGTH = 2560`.
- The teacher's mistakes become the student's. Read a sample before training.
- Do not put benchmark questions into the topics: the score would stop meaning anything.

## The training set: calculations for the no-thinking mode

The stock Qwen3-8B solves 89 % of `engineering_numeric` with thinking on and 61 % with it off, but
thinking costs about 10,000 tokens a problem (2026-12-20). Examples that long do not fit a 16 GB card,
and training on short thinking made v1 worse than the base. So this set trains the no-thinking mode only.

```bash
# .env in this folder (git-ignored): TEACHER_URL, TEACHER_KEY
python make_open_set.py --out-dir data_pilot/open --tries 1 --concurrency 10 --exclude <benchmark items.jsonl> ...
python make_distill_set.py --topics topics_general.txt --per-topic 17 --direct --max-tokens 1500 \
    --out data_pilot/open/general_direct.jsonl
python build_shards.py --domain data_pilot/open/train.jsonl --eval data_pilot/open/eval.jsonl \
    --replay data_pilot/open/general_direct.jsonl --no-headings
```

- `make_open_set.py` takes problems with human answers from `TIGER-Lab/WebInstruct-verified`, the teacher
  (Qwen3.8-27B, thinking off) solves them, and a solution is kept when it lands within 1 % of the human answer.
- Built 2026-12-21: 1,401 problems tried in 78 minutes, 663 kept; 602 for training, 60 held out, plus 236 general
  examples. 14 random ones read by hand were solved correctly. Closest likeness to a benchmark question: 0.11.
- It is closer to applied university physics than to engineering practice: electrical 212, thermal 159,
  mechanics 143, fluids 54, signals and waves 35. The labels come from keywords and are rough.
- The general examples were not checked for correctness: they are there to keep the ordinary answers in place.
- Rights: the dataset card says Apache-2.0, but its problems were collected from public web pages. Check that
  before a model trained on them is sold. Use a teacher whose licence allows training on its output; the Claude
  usage policy, for one, does not.
- Keep the stock base for questions that need thinking: this adapter is not trained for that mode.

### Problems written by the teacher: tried and dropped

`make_calc_set.py` (the 27B writes problems and code that computes the number) and `make_fast_set.py` (the 8B
solves them with thinking on) are kept for reference. Of 50 problems 22 passed the check and only 14 were sound
when read by hand (2026-12-21): missing data, contradictions or a false premise that both models accepted. The
27B did not catch these as a reviewer either.

### How many steps

Overfitting follows the number of times the model sees each example, not the step count alone.
`build_shards.py` prints the steps for one pass. Start with about one pass over the whole run (half of
that number per round at 2 rounds), and add steps only while the held-out loss still falls.

## What the worker logs (did it work?)

The shard carries `eval.jsonl` and `probes.jsonl`; neither is trained on. The worker measures
the base model before training and the adapter after every round:

| Log line | What it tells |
|---|---|
| `shard: ...` | examples kept and skipped, tokens per example |
| `round N step S: train loss, lr, grad norm` | the loss inside a round, every 5 optimizer steps |
| `round N: steps, mean train loss, seconds, examples/s, tokens/s, GPU peak` | cost of the round |
| `CHECK <when>: held-out loss (perplexity)` | lower than "before training" = closer to the teacher on unseen domain tasks |
| `ROUNDS ...` | one table, a row per round: all of the above plus adapter norm and how far it moved |

It worked when the held-out loss falls round over round and the logged answers still read as
sensible. Held-out loss rising while train loss falls is overfitting: fewer steps or more data.

## Where the adapter goes (`scripts/model_def.py`)

Qwen3-8B has 36 blocks. Each block has attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
1.5B parameters in total) and an MLP (`gate_proj`, `up_proj`, `down_proj`, 5.4B). The adapter
adds a small trainable correction next to the matrices you name; the base stays frozen.

Pick a recipe by goal (`RECIPE = "..."`), or set `RECIPE = None` and the three knobs by hand:

| `RECIPE` | Goal | Modules | Blocks (of 36) | Rank | Risk to what the model knows |
|---|---|---|---|---|---|
| `"style"` | tone, answer structure, format | attention | 18-35 | 8 | lowest |
| `"facts"` | terminology, domain facts, how a calculation runs | MLP | 9-26 | 32 | higher |
| `"skill"` (default) | a new kind of task, domain reasoning | attention + MLP | all | 32 | highest; needs replay |

The knobs behind the recipes:

| Knob | Value | Trainable at rank 16, all blocks | What it tends to change |
|---|---|---|---|
| `TARGET_MODULES` | `"attention_qv"` | 7.7M | what the model attends to; the lightest touch |
| | `"attention"` | 15.3M | style, structure, tool-call habits |
| | `"mlp"` | 28.3M | facts, terminology, method |
| | `"all"` | 43.6M | new skills |
| `LAYERS` | `"all"` or `(start, end)` in fractions of depth | scales with the range | early: reading the input; middle: solving; late: phrasing and deciding |
| `LORA_RANK` | 8 / 16 / 32-64 | scales linearly | how much change fits |

The "what it tends to change" columns are the common finding for decoder LLMs, not something
measured here: treat a recipe as where to start, and let the eval decide.

Order to try for a domain: `"skill"` with replay data. If general answers got worse, go down to
`"facts"`; if only the manner of answering has to change, `"style"` is enough and safest.

### Which depth matters: a layer test

Three more recipes put the same adapter (attention + MLP, rank 32, 29.1M parameters) on a different
third of the model, so a difference between them comes from depth and not from size:

| `RECIPE` | Blocks | Trainable |
|---|---|---|
| `"early_third"` | 0-11 | 29.1M |
| `"middle_third"` | 12-23 | 29.1M |
| `"late_third"` | 24-35 | 29.1M |
| `"skill"` (reference) | 0-35 | 87.3M |

1. Build the shard once and use the same zip, steps and rounds for every run.
2. Change only `RECIPE` in `scripts/model_def.py`, submit, wait for the end.
3. Copy `GLOBAL_MODEL.pt` under the recipe's name before the next run: a rerun overwrites it.
4. Score the stock base and every variant on the same card, in the same format.

On a test of about 100 problems, two variants a few points apart are not different. Compare them
problem by problem, and repeat the best two with another seed before choosing.

For another base model run `python inspect_modules.py <hf id>` first: it prints the block count
and the Linear names, without downloading weights. A name the model does not have stops the job
at start with the list of names it does have.

## Budget on one 16 GB card

| Setting | Default | Note |
|---|---|---|
| `MAX_LENGTH` | 2560 | prompt + thinking + answer; memory grows with it |
| `MAX_BATCH_SIZE` x `GRAD_ACCUM` | 1 x 16 | 16 examples per optimizer step |
| `MAX_STEPS_PER_ROUND` | 10 | 160 examples per worker per round |
| `num_rounds` (`configs/config_fed_server.json`) | 2 | more rounds risk overfitting on small datasets |

The worker logs the adapter size, GPU memory after load and the peak per round. Out of memory:
lower `MAX_LENGTH` first. No time estimate is given here: none has been measured.

## Measure before and after

Same questions, same settings, base against fine-tuned:

1. the held-out `shards/eval.jsonl` (the domain);
2. the quality suite in `reson_inference_benchmarks` (HumanEval+, MBPP+, AIME, GPQA Diamond):
   scores there must not fall by more than the run-to-run noise.

A domain gain with a general loss means too much adapter: fewer modules, later layers, lower
rank or more replay.

Against a bigger model: score the teacher on the same held-out set. The gap between base and
teacher is what there is to win; the share of it the fine-tune closes is the result.

## Two workers

`build_shards.py --shards 2`, one zip per worker. Each round both workers train their shard and
the server averages the two adapters. Averaging loses part of what each worker learned, so two
workers are not twice as fast for the same quality; the size of the loss has not been measured
on this platform. Compare one worker against two on the same data before relying on it.
