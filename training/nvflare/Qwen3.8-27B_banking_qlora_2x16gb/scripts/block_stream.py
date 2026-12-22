"""Train an adapter on a frozen 4-bit base that is larger than the GPU.

The base is a stack of equal blocks and only one of them computes at a time. So the blocks that
do not fit stay in RAM ("parked") and each is copied to the GPU for the moment it is needed:

    forward    copy block i in, compute, drop it                        i = 0 .. N-1
    backward   copy block i in, recompute it with gradients, drop it    i = N-1 .. 0

Nothing is written back: the base is frozen, only the adapter learns, and the adapter always
stays on the GPU. Dropping and recomputing is also what gradient checkpointing does, so blocks
that do fit ("resident") go through the same path, minus the copy.

The result is the same arithmetic as with the whole model on the GPU; the price is time.
The embedding table (2.4 GiB for Qwen3.8-27B) is only looked up, so it lives in RAM as well.

Public API:
    load_base(repo, device, resident)  -> model with .stream (a Streamer)
    Streamer.attach()                  after the adapter is added
    Streamer.promote(free_bytes)       parked -> resident while they fit
    check_machine(...)                 stops with numbers before anything is downloaded
"""
import json
import os
import re
import shutil
import time

import torch
from torch import nn

GiB = 2 ** 30
_NOTHING = {}


def _placeholder(dtype):
    return _NOTHING.setdefault(dtype, torch.empty(0, dtype=dtype))


# ── the machine ──────────────────────────────────────────────────────────────

def free_ram():
    """Bytes this process may still take: the host's free memory, or the container's limit if lower."""
    free = None
    try:
        with open("/proc/meminfo") as f:
            free = int(re.search(r"MemAvailable:\s+(\d+) kB", f.read()).group(1)) * 1024
    except (OSError, AttributeError):
        pass
    try:                                                   # cgroup v2; page cache can be reclaimed, so it is not "used"
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()
        if limit != "max":
            with open("/sys/fs/cgroup/memory.current") as f:
                used = int(f.read())
            with open("/sys/fs/cgroup/memory.stat") as f:
                cache = int(re.search(r"^inactive_file (\d+)", f.read(), re.M).group(1))
            left = int(limit) - used + cache
            free = left if free is None else min(free, left)
    except (OSError, AttributeError, ValueError):
        pass
    return free


def check_machine(device, vram_free=0, ram_free=0, disk_free=0, disk_path=None, say=print):
    """Raise before the download if the machine cannot hold the job. All sizes in bytes."""
    problems = []
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            problems.append("the card has no bf16 (needs RTX 30-series / A10 or newer)")
        free, cap = torch.cuda.mem_get_info(device)
        say(f"machine: {torch.cuda.get_device_name(device)}, {free / GiB:.1f} of {cap / GiB:.1f} GiB VRAM free")
        if free < vram_free:
            problems.append(f"{free / GiB:.1f} GiB of VRAM free, {vram_free / GiB:.1f} needed: "
                            f"is another program using the card?")
    ram = free_ram()
    if ram is not None:
        say(f"machine: {ram / GiB:.1f} GiB of RAM free, {ram_free / GiB:.1f} needed")
        if ram < ram_free:
            problems.append(f"{ram / GiB:.1f} GiB of RAM free, {ram_free / GiB:.1f} needed")
    if disk_path and disk_free:
        path = disk_path
        while not os.path.exists(path):
            path = os.path.dirname(path) or "/"
        disk = shutil.disk_usage(path).free
        say(f"machine: {disk / GiB:.0f} GiB of disk free at {path}, {disk_free / GiB:.0f} needed")
        if disk < disk_free:
            problems.append(f"{disk / GiB:.0f} GiB of disk free at {path}, {disk_free / GiB:.0f} needed")
    if problems:
        raise RuntimeError("this machine cannot run the job: " + "; ".join(problems))


# ── one block ────────────────────────────────────────────────────────────────

class Block:
    """One decoder block: its frozen weights are on the GPU (resident) or in RAM (parked)."""

    def __init__(self, module, device):
        self.module, self.device = module, device
        self.run = module.forward                          # the block's own forward
        self.params = [p for p in module.parameters() if not p.requires_grad]
        self.bytes = sum(p.data.numel() * p.data.element_size() for p in self.params)
        self.ram = None

    def park(self, pin):
        self.ram = []
        for p in self.params:
            home = torch.empty(p.data.shape, dtype=p.data.dtype, pin_memory=pin)
            home.copy_(p.data)
            self.ram.append(home)
        self._drop()

    def unpark(self):
        self._load()
        self.ram = None

    def _load(self):
        # Pinned RAM -> GPU without waiting: the copy and the block's own work queue on the same stream.
        for p, home in zip(self.params, self.ram):
            p.data = home.to(self.device, non_blocking=True, copy=True)

    def _drop(self):
        for p in self.params:
            p.data = _placeholder(p.data.dtype)

    def __enter__(self):
        if self.ram is not None:
            self._load()

    def __exit__(self, *exc):
        if self.ram is not None:
            self._drop()


class _Run(torch.autograd.Function):
    """Forward without keeping anything; backward recomputes the block and takes its gradients.

    The adapter's own gradients land in .grad during the inner backward, as in PyTorch's
    re-entrant checkpointing. There is no dropout inside a block here, so the recomputed pass
    is the same as the first one.
    """

    @staticmethod
    def forward(ctx, hidden, block, kwargs):
        ctx.block, ctx.kwargs = block, kwargs
        ctx.save_for_backward(hidden)
        with block:
            return block.run(hidden, **kwargs)

    @staticmethod
    def backward(ctx, grad):
        hidden = ctx.saved_tensors[0].detach().requires_grad_(True)
        with ctx.block, torch.enable_grad():
            torch.autograd.backward(ctx.block.run(hidden, **ctx.kwargs), grad)
        return hidden.grad, None, None


class RamEmbedding(nn.Module):
    """The embedding table in RAM: rows are looked up there and only the rows travel."""

    def __init__(self, weight, device):
        super().__init__()
        self.weight, self.device = nn.Parameter(weight, requires_grad=False), device

    def forward(self, ids):
        rows = nn.functional.embedding(ids.to("cpu"), self.weight).to(self.device)
        # The adapter's gradients need a graph that starts at the input: the base is frozen.
        return rows.requires_grad_(torch.is_grad_enabled())


# ── all blocks ───────────────────────────────────────────────────────────────

class Streamer:
    def __init__(self, layers, device, say=print):
        self.layers, self.device, self.say = layers, device, say
        self.blocks = [Block(m, device) for m in layers]
        self.pin = device.type == "cuda"

    def park(self, i):
        try:
            self.blocks[i].park(self.pin)
        except RuntimeError:
            if not self.pin:
                raise
            self.say("RAM could not be pinned; using ordinary RAM, copies will be slower")
            self.pin = False
            self.blocks[i].park(False)

    @property
    def parked(self):
        return [b for b in self.blocks if b.ram is not None]

    def attach(self):
        """Route every block through _Run. Call once, after the adapter was added."""
        for block in self.blocks:
            block.run = block.module.forward

            def forward(hidden, _block=block, **kwargs):
                if torch.is_grad_enabled():
                    return _Run.apply(hidden, _block, kwargs)
                with _block:
                    return _block.run(hidden, **kwargs)
            block.module.forward = forward

    def promote(self, free_bytes):
        """Move parked blocks to the GPU for good while they fit into free_bytes."""
        moved = 0
        for block in reversed(self.blocks):
            if block.ram is not None and block.bytes <= free_bytes:
                block.unpark()
                free_bytes -= block.bytes
                moved += 1
        return moved

    def copy_speed(self):
        """Bytes per second from RAM to the GPU, measured on one parked block (None without one)."""
        if not self.parked or self.device.type != "cuda":
            return None
        block, t = self.parked[0], []
        for _ in range(4):
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            with block:
                torch.cuda.synchronize(self.device)
                t.append(time.perf_counter() - t0)
        return block.bytes / min(t)

    def describe(self):
        parked = self.parked
        ram = sum(b.bytes for b in parked)
        gpu = sum(b.bytes for b in self.blocks) - ram
        return (f"{len(self.blocks) - len(parked)} blocks on the GPU ({gpu / GiB:.1f} GiB), "
                f"{len(parked)} parked in {'pinned ' if self.pin else ''}RAM ({ram / GiB:.1f} GiB)")


# ── loading a pre-quantized checkpoint ───────────────────────────────────────

def _files(repo):
    """{tensor name: file} of a safetensors checkpoint: a local folder or a Hugging Face id."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    root = repo if os.path.isdir(repo) else snapshot_download(
        repo, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    index = os.path.join(root, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return root, {k: os.path.join(root, v) for k, v in json.load(f)["weight_map"].items()}
    path = os.path.join(root, "model.safetensors")
    with safe_open(path, "pt") as f:
        return root, {k: path for k in f.keys()}


def load_base(repo, device, resident, dtype=torch.bfloat16, say=print):
    """Read a bitsandbytes 4-bit checkpoint block by block; a block that is not resident goes to RAM at once.

    from_pretrained would put the whole model on the GPU first, which is what does not fit.
    resident: how many blocks stay on the GPU (the last ones).
    Only the text model is built; a vision tower in the checkpoint is not read.
    """
    import bitsandbytes as bnb
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    root, where = _files(repo)
    config = AutoConfig.from_pretrained(root).get_text_config()
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    with torch.device("meta"):                             # the structure alone, no memory
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, attn_implementation="sdpa")
    model.requires_grad_(False)
    backbone, layers = model.model, model.model.layers

    # Checkpoint name -> name in the text model. Multimodal checkpoints keep it one level deeper.
    names = {k.replace("model.language_model.", "model.", 1): k for k in where
             if not re.match(r"(model\.)?(visual|mtp)\b", k)}
    handles = {}

    def read(name):
        key = names[name]
        if where[key] not in handles:
            handles[where[key]] = safe_open(where[key], "pt")
        return handles[where[key]].get_tensor(key)

    def place(prefix, module, target):
        """Fill every parameter and buffer under `module` from the checkpoint."""
        for name, child in list(module.named_modules()):
            full = f"{prefix}.{name}" if name else prefix
            stats = {k[len(full) + 1:]: read(k) for k in names if k.startswith(f"{full}.weight.")} \
                if isinstance(child, nn.Linear) else {}
            if stats:
                linear = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=child.bias is not None,
                                           compute_dtype=dtype, quant_type="nf4", device="meta")
                linear.weight = bnb.nn.Params4bit.from_prequantized(
                    data=read(f"{full}.weight"), quantized_stats=stats, requires_grad=False,
                    device=target, module=linear)
                linear.weight.quant_state.dtype = dtype
                if child.bias is not None:
                    linear.bias = nn.Parameter(read(f"{full}.bias").to(target, dtype), requires_grad=False)
                parent = module.get_submodule(name.rpartition(".")[0])
                setattr(parent, name.rpartition(".")[2], linear)
                continue
            for kind in (child._parameters, child._buffers):
                for key, old in list(kind.items()):
                    if old is None or f"{full}.{key}" not in names:
                        continue
                    new = read(f"{full}.{key}").to(target, dtype)
                    kind[key] = nn.Parameter(new, requires_grad=False) if kind is child._parameters else new

    streamer = None
    embed = read("model.embed_tokens.weight").to(dtype)
    backbone.embed_tokens = RamEmbedding(embed, device)
    backbone.rotary_emb = type(backbone.rotary_emb)(config=config).to(device)       # computed, not stored
    place("model.norm", backbone.norm, device)
    if "lm_head.weight" in names:
        place("lm_head", model.lm_head, device)
    else:                                                  # small models share it with the embedding
        model.lm_head.weight = nn.Parameter(embed.to(device), requires_grad=False)

    t0 = time.time()
    streamer = Streamer([], device, say)
    for i, layer in enumerate(layers):
        place(f"model.layers.{i}", layer, device)
        streamer.blocks.append(Block(layer, device))
        if i < len(layers) - resident:
            streamer.park(i)
    streamer.layers = layers
    handles.clear()

    empty = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if empty:
        raise RuntimeError(f"{len(empty)} tensors of the model are not in {repo}: {empty[:5]}")
    model.is_loaded_in_4bit = True                         # tells peft to use its 4-bit LoRA layer
    model.config.use_cache = False
    model.stream = streamer
    say(f"base: {repo}, read in {time.time() - t0:.0f} s; {streamer.describe()}; "
        f"embedding {embed.numel() * embed.element_size() / GiB:.1f} GiB in RAM")
    return model
