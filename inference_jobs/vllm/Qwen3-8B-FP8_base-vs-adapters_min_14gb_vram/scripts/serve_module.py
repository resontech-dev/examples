"""Stock Qwen3-8B FP8 and its LoRA adapters from a training job, on one 16 GB card.

    "assistant"          -> Qwen/Qwen3-8B-FP8 without an adapter
    "assistant:<name>"   -> the same weights with adapter <name>

Both ids answer from the same endpoint, with the engine settings of
../Qwen3-8B-FP8_chat_min_14gb_vram, so a test run against both shows what the
adapter changed and nothing else.

Where the adapter comes from
----------------------------
inference.yaml `model.path` names one file in your storage, and the platform
puts it at /app/model/<file name> on the worker. The file is either

  - a GLOBAL_MODEL.pt from training: one adapter, named after the recipe its
    layers match (skill, early_third, middle_third, late_third; otherwise sft);
  - any other <name>.pt: one adapter called <name>;
  - a .zip of several <name>.pt: one adapter per file.

Ray Serve LLM fetches adapters only from s3://, gs:// or Azure URLs, and a
replica gets no storage keys. So this module swaps Ray's adapter loader for one
that builds the PEFT folder from the local file. Ray 2.60 has both hooks:
LLMConfig.server_cls and LLMServer._init_multiplex_loader. The first request
to an adapter converts it (a few seconds); later requests reuse the folder.

NEEDS the Ray 2.60.0 image (vLLM 0.29.0, CUDA 13, driver R580+).
Booted 2026-12-22 on one RTX 5070 Ti 16 GB.
"""
import asyncio
import json
import os
import re
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

import ray.cloudpickle
from ray.llm._internal.serve.core.configs.llm_config import DiskMultiplexConfig
from ray.llm._internal.serve.utils.lora_serve_utils import LoraModelLoader
from ray.serve.llm import LLMConfig, LLMServer, build_openai_app


MODEL = "Qwen/Qwen3-8B-FP8"
REVISION = "220b46e3b2180893580a4454f21f22d3ebb187d3"
TRAINED_ON = "Qwen/Qwen3-8B"          # BASE_MODEL of the training job
ALPHA_PER_RANK = 2                    # LORA_ALPHA = 2 x LORA_RANK in the job's model_def.py
MAX_LORA_RANK = 32                    # raise it for an adapter of higher rank
MODEL_DIR = Path(os.environ.get("ADAPTER_DIR", "/app/model"))


def _get_work_dir() -> Path:
    """Return a user-scoped 0o700 cache dir under the system temp dir."""
    work_dir = Path(tempfile.gettempdir()) / f"reson_adapters-{os.getuid()}"
    try:
        work_dir.mkdir(mode=0o700)
    except FileExistsError:
        pass
    st = os.lstat(work_dir)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise RuntimeError(f"refusing unsafe adapter work dir: {work_dir}")
    os.chmod(work_dir, 0o700)
    return work_dir


def recipe_name(layers):
    """The recipe of model_def.py whose block range these layers are (Qwen3-8B has 36 blocks)."""
    if layers == list(range(36)):
        return "skill"
    for name, first in (("early_third", 0), ("middle_third", 12), ("late_third", 24)):
        if layers == list(range(first, first + 12)):
            return name
    return "sft"


def read_lora(source):
    """LoRA tensors from a training checkpoint, as a dict name -> tensor."""
    import torch

    state = torch.load(source, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    tensors = {k: torch.as_tensor(v).contiguous() for k, v in state.items() if ".lora_" in k}
    if not tensors:
        raise ValueError(f"{source} holds no LoRA weights")
    return tensors


def write_peft(tensors, out):
    """adapter_config.json + adapter_model.safetensors, the folder vLLM loads."""
    from safetensors.torch import save_file

    lora_a = {k: v for k, v in tensors.items() if ".lora_A" in k}
    rank = next(iter(lora_a.values())).shape[0]
    targets = sorted({k.split(".lora_A")[0].rsplit(".", 1)[-1] for k in lora_a})
    layers = sorted({int(m.group(1)) for k in lora_a for m in [re.search(r"\.layers\.(\d+)\.", k)] if m})
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": TRAINED_ON,
        "r": rank, "lora_alpha": ALPHA_PER_RANK * rank, "lora_dropout": 0.0, "bias": "none",
        "target_modules": targets, "layers_to_transform": layers or None,
        "fan_in_fan_out": False, "inference_mode": True, "use_rslora": False, "use_dora": False,
        "modules_to_save": None,
    }, indent=2))
    save_file(tensors, str(out / "adapter_model.safetensors"))
    return rank, targets, layers


def unpack_all():
    """Build a PEFT folder for every adapter in MODEL_DIR. Returns name -> folder."""
    files = sorted(p for p in MODEL_DIR.glob("*") if p.suffix in (".pt", ".zip"))
    if not files:
        seen = sorted(p.name for p in MODEL_DIR.glob("*")) if MODEL_DIR.exists() else "missing"
        raise FileNotFoundError(f"no .pt or .zip in {MODEL_DIR} (found: {seen}); check model.path in inference.yaml")
    work_dir = _get_work_dir()
    sources = []                                       # (name or None, file to read)
    for f in files:
        if f.suffix == ".pt":
            sources.append((None if f.stem == "GLOBAL_MODEL" else f.stem, f))
            continue
        target = work_dir / "_zip" / f.stem
        with zipfile.ZipFile(f) as z:
            for member in z.namelist():
                if member.endswith(".pt") and not member.startswith("__MACOSX"):
                    z.extract(member, target)
                    p = target / member
                    sources.append((None if p.stem == "GLOBAL_MODEL" else p.stem, p))
    ready = {}
    for name, src in sources:
        tmp = work_dir / "_tmp"
        rank, targets, layers = write_peft(read_lora(src), tmp)
        name = re.sub(r"[^A-Za-z0-9_-]+", "-", name or recipe_name(layers))
        print(f"[adapters] {name} from {src.name}: rank {rank}, alpha {ALPHA_PER_RANK * rank}, "
              f"{targets}, blocks {layers[0]}-{layers[-1]} ({len(layers)})", flush=True)
        if name in ready:
            raise ValueError(f"two adapters are called {name!r}: rename one of the .pt files")
        final = work_dir / name
        if final.exists():
            for old in final.iterdir():
                old.unlink()
            final.rmdir()
        tmp.rename(final)
        ready[name] = str(final)
    print(f"[adapters] ready: {', '.join('assistant:' + n for n in ready)}", flush=True)
    return ready


class LocalAdapterLoader(LoraModelLoader):
    """Ray's loader downloads <bucket>/<name>/; this one reads the file the platform put on the worker."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = asyncio.Lock()
        self._folders = None

    async def load_model_from_config(self, lora_model_id, llm_config):
        # Imported here, on the replica: at module level it would be pickled by
        # value with this class, and it holds a threading.Lock, which cannot be
        # pickled (first boot, 2026-12-22). This is also the counter Ray's own
        # loader uses, so adapter ids stay unique.
        from ray.llm._internal.common.models import global_id_manager

        async with self._lock:
            if lora_model_id not in self.disk_cache:
                if self._folders is None:
                    self._folders = await asyncio.to_thread(unpack_all)
                name = lora_model_id.split(":", 1)[1]
                if name not in self._folders:
                    raise ValueError(f"no adapter {name!r}; this endpoint has: "
                                     + ", ".join("assistant:" + n for n in self._folders))
                self.disk_cache[lora_model_id] = DiskMultiplexConfig(
                    model_id=lora_model_id, max_total_tokens=None,
                    local_path=self._folders[name], lora_assigned_int_id=global_id_manager.next())
        return self.disk_cache[lora_model_id]


class AdapterServer(LLMServer):
    def _init_multiplex_loader(self, model_downloader_cls=None):
        super()._init_multiplex_loader(LocalAdapterLoader)


# The replica runs on the worker, where this file may not be importable: send
# the two classes above to it by value instead of by module name. Everything
# they use from module level goes with them, so keep it to plain values,
# functions and classes; import objects such as locks or clients inside methods.
ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])


llm_config = LLMConfig(
    model_loading_config=dict(
        model_id="assistant",
        model_source=MODEL,
    ),

    accelerator_type=None,                        # consumer GPUs carry no Ray accelerator label
    server_cls=AdapterServer,

    # No dynamic_lora_loading_path: the router then sends "assistant:<name>" to
    # the replica without looking in any bucket, and /v1/models lists only "assistant".
    lora_config=dict(max_num_adapters_per_replica=4),

    deployment_config=dict(
        autoscaling_config=dict(min_replicas=1, max_replicas=1),
        max_ongoing_requests=8,
        max_queued_requests=32,
        graceful_shutdown_timeout_s=120,
    ),

    engine_kwargs=dict(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        max_model_len=16384,                      # prompt + thinking + answer
        max_num_seqs=4,
        gpu_memory_utilization=0.90,              # needs ~14.3 GiB free at boot: nothing else on the card
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        dtype="auto",                             # FP8 Linear layers, BF16 the rest

        # LoRA. Two adapter slots on the GPU at rank 32 cost about 0.35 GB of KV cache.
        enable_lora=True,
        max_lora_rank=MAX_LORA_RANK,
        max_loras=2,
        # If boot runs out of memory while capturing CUDA graphs, try enforce_eager=True.

        revision=REVISION,
        tokenizer_revision=REVISION,

        enable_auto_tool_choice=True,
        tool_call_parser="hermes",                # Qwen3-8B (qwen3_coder is for Qwen3-Coder)
        reasoning_parser="qwen3",                 # <think>…</think> goes to the `reasoning` field
    ),

    # No phone-home: vLLM otherwise sends a usage report at boot (model, GPU,
    # versions; no prompt text).
    runtime_env=dict(env_vars={
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }),
)


app = build_openai_app({"llm_configs": [llm_config]})
