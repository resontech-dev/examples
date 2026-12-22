from wan_lora_utils import make_fl_adapter

# Wan2.2-TI2V-5B (Apache-2.0): text-to-video and image-to-video in one 5B model,
# the checkpoint the Wan2.2 inference job serves, so the LoRA drops into it.
#
# What fits where (one GPU per worker; sizing estimates, not measured runs):
#   12 GB   QUANT = "nf4"
#   16 GB   defaults. If it runs out of memory: QUANT = "nf4", or fewer FRAMES
#           in build_shards.py. Start with still images: they need far less.
#   24 GB   832 x 480 at 81 frames, LORA_RANK = 32
#   48 GB   1280 x 704, the size the model was trained at
# Clip size and length are set in build_shards.py.
BASE_MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
REVISION = "b8fff7315c768468a5333511427288870b2e9635"
LORA_RANK = 16
LORA_ALPHA = 16            # the serving job assumes alpha == rank unless told otherwise
STEPS_PER_ROUND = 200      # optimizer steps per worker per round
MAX_BATCH_SIZE = 1
QUANT = None               # None = bf16 base (10 GB) | "nf4" = 4-bit base (about 3 GB)
IMAGE_TO_VIDEO_SHARE = 0.3 # share of steps that keep the first frame, for "animate this photo"

fl_train_model = make_fl_adapter(
    BASE_MODEL,
    revision=REVISION,
    lora_rank=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    steps_per_round=STEPS_PER_ROUND,
    max_batch_size=MAX_BATCH_SIZE,
    quant=QUANT,
    i2v_share=IMAGE_TO_VIDEO_SHARE,
)
