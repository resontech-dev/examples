from voice_utils import make_fl_adapter

# Orpheus-TTS 3B (Apache-2.0): Llama-3.2-3B that emits SNAC audio tokens.
# `unsloth/orpheus-3b-0.1-ft` is an ungated mirror of canopylabs/orpheus-3b-0.1-ft.
#
# What fits where (one GPU per worker):
#   12 GB   LOAD_IN_4BIT = True,  MAX_AUDIO_S = 12
#   16 GB   bf16 base (default),  MAX_AUDIO_S = 20, batch 2
#   24 GB+  LORA_RANK = 64, batch 4, clips up to 30 s
# More workers = more speakers or more hours per voice in the same wall-clock:
# one shard per site, recordings never leave it.
BASE_MODEL = "unsloth/orpheus-3b-0.1-ft"
LORA_RANK = 32
LOAD_IN_4BIT = False
MAX_AUDIO_S = 20.0
MAX_BATCH_SIZE = 2

fl_train_model = make_fl_adapter(
    BASE_MODEL,
    lora_rank=LORA_RANK,
    load_in_4bit=LOAD_IN_4BIT,
    max_audio_s=MAX_AUDIO_S,
    max_batch_size=MAX_BATCH_SIZE,
)
