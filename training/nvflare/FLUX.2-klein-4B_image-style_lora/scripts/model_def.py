from flux_lora_utils import make_fl_adapter

# FLUX.2 [klein] 4B Base (Apache-2.0), the undistilled model BFL recommends for
# fine-tuning. Serve the LoRA on the fast 4-step FLUX.2-klein-4B: both models
# have the same 169 tensors of the same shapes, and the layers compared differ
# by about 3 %. BFL does not promise that a LoRA carries over, so look at the
# result of preview.py; if it looks weak there, serve it on Base.
#
# What fits where (one GPU per worker; sizing estimates, not measured runs):
#   16 GB   RESOLUTION 768,  rank 16, batch 1              (default)
#   24 GB   RESOLUTION 1024, rank 32, batch 2
#   48 GB+  black-forest-labs/FLUX.2-klein-base-9B, RESOLUTION 1024, rank 32-64
# More workers: each site trains on its own images (its own characters,
# products or brand assets) and the server averages the adapters.
BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
LORA_RANK = 16
LORA_ALPHA = 16            # the serving job assumes alpha == rank unless told otherwise
RESOLUTION = 768
STEPS_PER_ROUND = 200      # optimizer steps per worker per round
MAX_BATCH_SIZE = 1

fl_train_model = make_fl_adapter(
    BASE_MODEL,
    lora_rank=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    resolution=RESOLUTION,
    steps_per_round=STEPS_PER_ROUND,
    max_batch_size=MAX_BATCH_SIZE,
)
