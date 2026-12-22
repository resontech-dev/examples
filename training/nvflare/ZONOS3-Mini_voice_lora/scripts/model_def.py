from zonos3_utils import make_fl_adapter

# ZONOS3-Mini (Apache-2.0): 886M parameters, about 100M active per token,
# 43 languages including Ukrainian. The base takes about 2 GB in bf16, so card
# size is rarely the limit; the codec (5.3 GB) is loaded once to encode the
# recordings and then freed.
#
# What fits where (one GPU per worker, estimates until a GPU run confirms them):
#    8 GB   MAX_BATCH_SIZE = 4,  MAX_AUDIO_S = 12
#   16 GB   defaults
#   24 GB+  MAX_BATCH_SIZE = 16, LORA_RANK = 64 for several hours of speech
# More workers = more speakers: one shard per site, recordings never leave it.
BASE_MODEL = "Zyphra/ZONOS3-Mini"
REVISION = "8843977b1f3340c2bd8d7082692809ad5189e33c"
LORA_RANK = 32
MAX_AUDIO_S = 15.0          # longer clips are skipped; split them into sentences first
MAX_REF_S = 10.0            # how much of another clip is shown as the voice sample
MAX_BATCH_SIZE = 8
KEEP_BEST = True            # drop a round that makes the held-out loss worse

fl_train_model = make_fl_adapter(
    BASE_MODEL,
    revision=REVISION,
    lora_rank=LORA_RANK,
    max_audio_s=MAX_AUDIO_S,
    max_ref_s=MAX_REF_S,
    max_batch_size=MAX_BATCH_SIZE,
    keep_best=KEEP_BEST,
)
