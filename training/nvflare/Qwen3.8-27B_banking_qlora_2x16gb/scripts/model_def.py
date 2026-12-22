from fedlora_utils import make_fl_adapter

# Qwen3.8-27B, LoRA on 4-bit weights, two or more workers with ONE 16 GB card each, in any location.
# The 4-bit weights take 20 GiB and the card has 15.5: the embedding and part of the blocks wait in RAM,
# a block is copied to the card when its turn comes (block_stream.py).

BASE_MODEL = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"   # Apache-2.0, 22 GB download, once per worker

# ── the experiment ───────────────────────────────────────────────────────────
TRAIN_ROUNDS = 4             # configs/config_fed_server.json needs num_rounds = TRAIN_ROUNDS + 1 (the last round only tests)
EVAL_AT = (0, 2, 4)          # rounds that start with the test: 0 = the untouched base, 4 = the final averaged model
TRAIN_A = False              # False: A is frozen and equal on all workers, so averaging loses nothing
SEED = 1234                  # must be the same on every worker: A is drawn from it

# ── the adapter ──────────────────────────────────────────────────────────────
LORA_RANK = 8                # 54M numbers next to the matrices of all 64 blocks (B, the trained half, and A): 218 MB per exchange
TARGETS = "all"              # "attention" halves the exchange and changes less of the model
LR = 3e-4                    # a starting point, not tuned for the 27B

# ── memory of one 16 GB card ─────────────────────────────────────────────────
RESIDENT = 20                # blocks on the GPU from the start; more move in after the largest batch was measured
MARGIN_GIB = 1.0             # never filled
BATCH = 8                    # examples per optimizer step
MICRO_BATCH = 2              # examples on the card at once; 1 if the card runs out of memory
EVAL_BATCH = 8
MAX_LENGTH = 1024            # tokens; longer examples are skipped

# ── safety limits ────────────────────────────────────────────────────────────
MAX_MINUTES = 30             # training time per round; what is learned by then is sent
NEED_VRAM_GIB = 14.0         # checked before the download: free memory on the card,
NEED_RAM_GIB = 18.0          #   RAM (parked blocks 11 + embedding 2.4 + room to load),
NEED_DISK_GIB = 30.0         #   disk (skipped when the model is already there)

fl_train_model = make_fl_adapter(
    BASE_MODEL, TRAIN_ROUNDS, EVAL_AT, rank=LORA_RANK, targets=TARGETS, train_a=TRAIN_A, lr=LR,
    batch=BATCH, micro_batch=MICRO_BATCH, eval_batch=EVAL_BATCH, max_length=MAX_LENGTH,
    resident=RESIDENT, margin_gib=MARGIN_GIB, max_minutes=MAX_MINUTES,
    need_vram_gib=NEED_VRAM_GIB, need_ram_gib=NEED_RAM_GIB, need_disk_gib=NEED_DISK_GIB, seed=SEED,
)
