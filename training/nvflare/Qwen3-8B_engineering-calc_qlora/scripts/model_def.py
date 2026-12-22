from chat_lora_utils import RECIPES, make_fl_adapter

# Domain fine-tune of a small reasoning model: Qwen3-8B, QLoRA, one 16 GB card
# per worker. One worker = one shard; N workers = N shards (build_shards.py --shards N).
#
# WHAT to train on is the shard. WHERE the adapter goes is the block below;
# README.md has the table of what each choice tends to change.

BASE_MODEL = "Qwen/Qwen3-8B"      # 36 blocks, hidden 4096; run inspect_modules.py for another base

# ── where the adapter goes ───────────────────────────────────────────────────
# Pick a recipe by goal, or set RECIPE = None and fill the three knobs by hand.
#   "style"     tone, answer structure, format        attention, later half,  rank 8
#   "facts"     terminology, domain facts, method     mlp, middle half,       rank 32
#   "skill"     a new kind of task (needs replay)     everything, all layers, rank 32
# To learn which depth matters, train the same shard with each of these and compare with "skill":
#   "early_third" / "middle_third" / "late_third"     everything, 12 of 36 blocks, rank 32 (equal size)
RECIPES = {**RECIPES,
           "early_third": ("all", (0, 1 / 3), 32),
           "middle_third": ("all", (1 / 3, 2 / 3), 32),
           "late_third": ("all", (2 / 3, 1), 32)}
RECIPE = "late_third"             # layer test, run 2 of 4 (2026-12-22); "skill" ran first: no gain, worse on engineering_calc
TARGET_MODULES = "attention"      # used when RECIPE is None: "attention_qv" | "attention" | "mlp" | "all" | ["q_proj", ...]
LAYERS = "all"                    # used when RECIPE is None: "all" | (start, end) fractions of depth
LORA_RANK = 16                    # used when RECIPE is None: 8 light, 16 default, 32-64 for new skills
if RECIPE:
    TARGET_MODULES, LAYERS, LORA_RANK = RECIPES[RECIPE]
LORA_ALPHA = 2 * LORA_RANK        # strength = alpha / rank; keep alpha = 2 x rank
# ── memory and step budget (16 GB card) ──────────────────────────────────────
LOAD_IN_4BIT = True               # QLoRA: ~6 GB of weights. False = bf16 LoRA, ~17 GB, needs 24 GB
MAX_LENGTH = 2560                 # prompt + thinking + answer, tokens; longer examples are skipped
MAX_BATCH_SIZE = 1                # 2 only with MAX_LENGTH <= 1024
GRAD_ACCUM = 16                   # one optimizer step = MAX_BATCH_SIZE x GRAD_ACCUM examples
MAX_STEPS_PER_ROUND = 26          # 26 x 16 = 416 examples per round; 2 rounds = about 1 pass over the 838-example shard
MAX_LR = 1e-4                     # upper bound; the job's learning_rate is clipped to it
# ─────────────────────────────────────────────────────────────────────────────

fl_train_model = make_fl_adapter(
    BASE_MODEL,
    lora_rank=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    target_modules=TARGET_MODULES,
    layers=LAYERS,
    load_in_4bit=LOAD_IN_4BIT,
    max_length=MAX_LENGTH,
    max_batch_size=MAX_BATCH_SIZE,
    max_lr=MAX_LR,
    grad_accum=GRAD_ACCUM,
    max_steps_per_round=MAX_STEPS_PER_ROUND,
)
