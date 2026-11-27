from chat_lora_utils import make_fl_adapter

# Text -> CadQuery: describe a part in words, get Python that builds the solid.
# The adapter is generic (chat `messages` in, LoRA out): swap BASE_MODEL and the
# shards and the same job tunes any chat model on any instruction data.
#
# Base model ladder (one GPU per worker; QLoRA = 4-bit base, LoRA = bf16 base):
#   16 GB   Qwen/Qwen2.5-7B-Instruct, QLoRA, MAX_LENGTH 1024, batch 2   (default)
#   24 GB   same base in bf16 LoRA (LOAD_IN_4BIT = False), or 14B QLoRA
#   48 GB   Qwen/Qwen2.5-Coder-32B-Instruct QLoRA, MAX_LENGTH 2048
#   80 GB+  32B bf16 LoRA; 70B-class QLoRA
# These are sizing estimates from parameter counts, not measured runs.
#
# Qwen2.5-7B-Instruct is the default because the multi-LoRA inference job
# serves that base (AWQ) and accepts adapters up to rank 32.
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_RANK = 16
LORA_ALPHA = 32
LOAD_IN_4BIT = True
MAX_LENGTH = 1024
MAX_BATCH_SIZE = 2
# Cap optimizer steps per round (-1 = full local epochs). 100k examples on one
# 16 GB card is many hours per epoch; a step budget keeps rounds short.
MAX_STEPS_PER_ROUND = 150

fl_train_model = make_fl_adapter(
    BASE_MODEL,
    lora_rank=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    load_in_4bit=LOAD_IN_4BIT,
    max_length=MAX_LENGTH,
    max_batch_size=MAX_BATCH_SIZE,
    max_steps_per_round=MAX_STEPS_PER_ROUND,
)
