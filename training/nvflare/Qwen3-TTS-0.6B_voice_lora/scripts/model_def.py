from qwen3tts_utils import make_fl_adapter

# Qwen3-TTS Base (Apache-2.0): 10 languages (Chinese, English, Japanese, Korean,
# German, French, Russian, Portuguese, Spanish, Italian). No Ukrainian: use
# ZONOS3-Mini_voice_lora for that.
#
# What fits where (one GPU per worker, estimates until a GPU run confirms them):
#    8 GB   0.6B, MAX_BATCH_SIZE = 2
#   16 GB   0.6B with defaults, or 1.7B with MAX_BATCH_SIZE = 2
#   24 GB+  1.7B, MAX_BATCH_SIZE = 8
BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"        # or "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"   # 1.7B: "main", or pin its own commit
LORA_RANK = 32
MAX_AUDIO_S = 15.0
MAX_BATCH_SIZE = 4
KEEP_BEST = True            # drop a round that makes the held-out loss worse

fl_train_model = make_fl_adapter(
    BASE_MODEL,
    revision=REVISION,
    lora_rank=LORA_RANK,
    max_audio_s=MAX_AUDIO_S,
    max_batch_size=MAX_BATCH_SIZE,
    keep_best=KEEP_BEST,
)
