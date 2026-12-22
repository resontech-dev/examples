# Qwen3-8B_banking_qlora_1-vs-2-workers: what does the second worker give, and what does it cost?

The same fine-tune of [Qwen3-8B](https://huggingface.co/unsloth/Qwen3-8B-unsloth-bnb-4bit) on one 16 GB card and on
two, with the same examples and the same 1,000 test questions. It is also the rehearsal for
[the 27B job](../Qwen3.8-27B_banking_qlora_2x16gb/README.md): the code is identical, only `scripts/model_def.py`,
the shard sizes and `min_clients` differ.

> **Status:** tested on a Mac with a small model and through the NVFlare simulator, not on an NVIDIA card yet.
> Details: [What is tested](../Qwen3.8-27B_banking_qlora_2x16gb/README.md#what-is-tested).

## The runs

| Run | Shards | Change in `scripts/model_def.py` | Question |
|---|---|---|---|
| **A** | `--workers 1` | none | the reference |
| **B** | `--workers 2` | none | **what does splitting the data over two cards cost and save?** |
| C, optional | `--workers 1` | `TRAIN_A = True` | what does freezing A cost? |
| D, optional | `--workers 1` | `RESIDENT = 0`, `NEED_RAM_GIB = 12.0` | same accuracy as A with every block in RAM? how much slower? |
| E, optional | `--workers 2` | `TRAIN_A = True` | does the frozen A pay off with two workers? |

A and B are the minimum. D is the check to make before trusting the 27B run: it must score like A.

```bash
python build_shards.py --workers 1        # run A: 1,232 examples in one shard
python build_shards.py --workers 2        # run B: the same examples, 616 in each
```

Submit `scripts/`, `configs/`, `requirements/requirements.txt` and the shards, one worker per shard. Give every run
its own job name, or copy `GLOBAL_MODEL.pt` away first: a rerun of the same folder overwrites it.

Per worker: a 16 GB card with 12 GB free, 8 GB of RAM free, 12 GB of disk. Expected time after the download:
roughly 15 minutes for A and 11 for B, about 7 of them testing (estimated from the measured 1,071 tokens/s).

## The result

```bash
python compare_runs.py A=a.txt B=b_worker0.txt,b_worker1.txt
```

It prints accuracy before and after, training time and speed, and compares the runs question by question.
`p` below 0.05 means the difference is real; above it, 1,000 questions cannot tell the runs apart.

How to read it:

- **Time.** The ideal for B is half of A. Rounds wait for the slowest card. Only training time is compared, tests are not.
- **Accuracy.** B makes half as many optimizer steps as A, each with fresh information from two shards. If B is worse,
  that is the price of splitting; with a frozen, shared A none of it comes from the averaging itself.
- One run per setting has its own luck. Before quoting a small difference, repeat A and B with another `SEED`.

Limits, log lines and troubleshooting are the same as in
[the 27B job](../Qwen3.8-27B_banking_qlora_2x16gb/README.md#what-the-worker-log-shows).

Data: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets), PolyAI, CC BY 4.0.
