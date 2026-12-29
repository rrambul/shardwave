"""Loads the stages that a worker serves."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer

from . import gpt2, llama
from .stages import LayerStage, Matmul, Stage, Text

# Architecture, repository and commit of each model.
MODELS = {
    "gpt2": (
        gpt2.Model,
        "openai-community/gpt2",
        "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    ),
    "smollm2": (
        llama.Model,
        "HuggingFaceTB/SmolLM2-135M",
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    ),
}

# The type of the parameters and the KV cache, by its name on the command line.
DTYPES = {"f32": torch.float32, "bf16": torch.bfloat16}


def pick_device(name: str) -> torch.device:
    """Resolves auto to the fastest device present. Refuses a named one that is absent."""
    present = {"cuda": torch.cuda.is_available, "mps": torch.backends.mps.is_available}
    if name in present and not present[name]():
        raise ValueError(f"device {name} is not available on this machine")
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def report(device: torch.device) -> Stage:
    """Returns the stage that names the device, which the node cannot know after auto."""
    name = np.frombuffer(device.type.encode(), np.uint8)
    return lambda req: (name, 0)


def load(
    name: str,
    first: int,
    last: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, Stage], Callable[[bytes], None]]:
    """Returns the stages by name, and the function that releases a session."""
    if name == "matmul":
        if last != first + 1:
            raise ValueError("a matmul worker serves exactly one layer")
        if dtype != torch.float32:
            raise ValueError("matmul runs only in f32")
        name = f"matmul/{first}:{last}"
        stages = {name: Matmul(first, device), f"{name}/device": report(device)}
        return stages, lambda session: None
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, want matmul, {' or '.join(MODELS)}")

    arch, repo, revision = MODELS[name]

    def fetch(file: str) -> Path:
        return Path(hf_hub_download(repo, file, revision=revision))

    return load_files(name, arch, fetch, first, last, device, dtype)


def load_files(
    name: str,
    arch: type[gpt2.Model] | type[llama.Model],
    fetch: Callable[[str], Path],
    first: int,
    last: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, Stage], Callable[[bytes], None]]:
    """Builds the stages of a language model from the files that fetch returns."""
    raw = json.loads(fetch("config.json").read_text())
    cfg = arch.Config.from_json(raw)
    if not 0 <= first < last <= cfg.layers:
        raise ValueError(f"layers {first}:{last} are not within 0:{cfg.layers}")

    layers = LayerStage(
        load_model(arch, cfg, fetch("model.safetensors"), first, last, device, dtype), device
    )
    name = f"{name}/{first}:{last}"
    stages: dict[str, Stage] = {
        name: layers,
        f"{name}/next": layers.next,
        f"{name}/device": report(device),
    }
    if first == 0:
        tokenizer = Tokenizer.from_file(fetch("tokenizer.json")).compile()
        text = Text(tokenizer, cfg.vocab, [raw["eos_token_id"]])
        stages |= {
            f"{name}/encode": text.encode,
            f"{name}/decode": text.decode,
            f"{name}/eos": text.eos,
        }
    return stages, layers.release


def load_model(
    arch: type[gpt2.Model] | type[llama.Model],
    cfg: gpt2.Config | llama.Config,
    weights: Path,
    first: int,
    last: int,
    device: torch.device,
    dtype: torch.dtype,
) -> gpt2.Model | llama.Model:
    """Reads only the tensors that layers [first, last) need, as dtype.

    A tensor that the whole model has no place for is an error: without it, a
    variant of the architecture would load and give wrong scores.
    """
    with torch.device("meta"):
        model = arch(cfg, first, last)
        known = {arch.prefix + name for name in arch(cfg, 0, cfg.layers).state_dict()}
    state = {}
    with safe_open(weights, framework="pt") as f:
        unknown = sorted(n for n in set(f.keys()) - known if not n.endswith(arch.ignored))
        if unknown:
            raise ValueError(f"{len(unknown)} tensors are not supported, such as {unknown[0]}")
        for name in model.state_dict():
            t = f.get_tensor(arch.prefix + name)
            if name.endswith(arch.transposed):
                t = t.T
            state[name] = t.to(device, dtype).contiguous()
    model.load_state_dict(state, assign=True)
    return model.eval().requires_grad_(False)
