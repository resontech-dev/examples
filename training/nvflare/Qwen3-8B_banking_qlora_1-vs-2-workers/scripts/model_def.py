from fedlora_utils import make_fl_adapter

# Qwen3-8B, LoRA on 4-bit weights, one 16 GB card per worker. The same job runs with 1 worker and with 2:
# README.md has the runs to compare. Everything below stays the same between them.

BASE_MODEL = "unsloth/Qwen3-8B-unsloth-bnb-4bit"      # Apache-2.0, 7.5 GB download, once per worker

# ── the experiment ───────────────────────────────────────────────────────────
TRAIN_ROUNDS = 4             # configs/config_fed_server.json needs num_rounds = TRAIN_ROUNDS + 1 (the last round only tests)
EVAL_AT = (0, 2, 4)          # rounds that start with the test: 0 = the untouched base, 4 = the final averaged model
TRAIN_A = False              # False: A is frozen and equal on all workers, so averaging loses nothing
SEED = 1234                  # must be the same on every worker: A is drawn from it

# ── the adapter ──────────────────────────────────────────────────────────────
LORA_RANK = 8                # the same as in the 27B job
TARGETS = "all"
LR = 3e-4                    # a starting point, not tuned

# ── memory of one 16 GB card ─────────────────────────────────────────────────
RESIDENT = 99                # all 36 blocks stay on the GPU; 0 = all wait in RAM (run D: what does that cost?)
MARGIN_GIB = 1.0             # never filled
BATCH = 8                    # examples per optimizer step
MICRO_BATCH = 2              # examples on the card at once
EVAL_BATCH = 16
MAX_LENGTH = 1024            # tokens; longer examples are skipped

# ── safety limits ────────────────────────────────────────────────────────────
MAX_MINUTES = 30             # training time per round; what is learned by then is sent
NEED_VRAM_GIB = 12.0         # checked before the download: free memory on the card,
NEED_RAM_GIB = 8.0           #   RAM (12 for run D),
NEED_DISK_GIB = 12.0         #   disk (skipped when the model is already there)

fl_train_model = make_fl_adapter(
    BASE_MODEL, TRAIN_ROUNDS, EVAL_AT, rank=LORA_RANK, targets=TARGETS, train_a=TRAIN_A, lr=LR,
    batch=BATCH, micro_batch=MICRO_BATCH, eval_batch=EVAL_BATCH, max_length=MAX_LENGTH,
    resident=RESIDENT, margin_gib=MARGIN_GIB, max_minutes=MAX_MINUTES,
    need_vram_gib=NEED_VRAM_GIB, need_ram_gib=NEED_RAM_GIB, need_disk_gib=NEED_DISK_GIB, seed=SEED,
)
