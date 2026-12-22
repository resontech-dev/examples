from flux3_lora_utils import make_fl_adapter

# FLUX 3 Image [klein] Base, 5.6B. Two things to do before the first run:
#   1. accept the licence at huggingface.co/black-forest-labs/flux-3-image-klein-base
#   2. set HF_TOKEN on the worker: the repo is gated.
# Read the licence, it is not Apache-2.0 (see README). For Apache-2.0 weights
# use FLUX.2-klein-4B_image-style_lora with FLUX.2 [klein] Base.
#
# What fits where (one GPU per worker; sizing estimates, not measured runs):
#   16 GB   QUANT "nf4", RESOLUTION 768, rank 16           (default)
#   24 GB   QUANT None (bf16), RESOLUTION 1024, rank 32
BASE_MODEL = "black-forest-labs/flux-3-image-klein-base"
REVISION = "617a460237d514f6affc64684ca4e7fb2edecd5c"
QUANT = "nf4"              # "nf4": 4-bit base weights; None: bf16, about 11 GB
LORA_RANK = 16
LORA_ALPHA = 16            # the serving job assumes alpha == rank unless told otherwise
RESOLUTION = 768
STEPS_PER_ROUND = 300      # optimizer steps per worker per round

fl_train_model = make_fl_adapter(
    BASE_MODEL,
    revision=REVISION,
    quant=QUANT,
    lora_rank=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    resolution=RESOLUTION,
    steps_per_round=STEPS_PER_ROUND,
)
