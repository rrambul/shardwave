"""Writes tiny random models into a Hugging Face hub cache, so that tests need no download.

uv run --project python python python/tests/tiny_hub.py DIR

A worker started with HF_HUB_CACHE=DIR and HF_HUB_OFFLINE=1 then loads them as
the models of the same names, each with 4 layers and a context of 2048 tokens.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from shardwave_worker import gpt2, llama
from shardwave_worker.load import MODELS

LAYERS = 4
EOS = "<|endoftext|>"
SYLLABLES = [c + v for c in "bcdfghjklmnpqrstvwxyz" for v in "aeiou"]
# The characters that stand for the 256 bytes in GPT-2's tokenizer; Ġ is the space.
BYTES = [chr(c) for c in (*range(33, 127), *range(161, 173), *range(174, 256), *range(256, 324))]
# In the order of their ids. The models write only syllables, but any text can be encoded.
VOCAB = [EOS, *BYTES, *SYLLABLES, *("Ġ" + s for s in SYLLABLES)]
FIRST_SYLLABLE = 1 + len(BYTES)

CONFIGS = {
    gpt2.Model: {
        "vocab_size": len(VOCAB),
        "n_positions": 2048,
        "n_embd": 48,
        "n_layer": LAYERS,
        "n_head": 4,
        "layer_norm_epsilon": 1e-5,
        "eos_token_id": 0,
    },
    llama.Model: {
        "vocab_size": len(VOCAB),
        "max_position_embeddings": 2048,
        "hidden_size": 48,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 96,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000,
        "tie_word_embeddings": True,
        "eos_token_id": 0,
    },
}

# Large weights keep greedy text from settling into a loop. With these seeds the
# two best logits also stay further apart than the rounding differences between
# a cached pass and a prefill, so a resumed generation picks the same tokens.
SEEDS = {gpt2.Model: 0, llama.Model: 7}
SCALES = {"wte.weight": 0.25, "wpe.weight": 0.5, "ln_f.weight": 4, "embed_tokens.weight": 1}


def tokenizer() -> dict:
    """Returns the tokenizer.json of a byte-level BPE that knows the syllables."""
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True}
    return {
        "version": "1.0",
        "added_tokens": [
            {
                "id": 0,
                "content": EOS,
                "special": True,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
            }
        ],
        "pre_tokenizer": byte_level,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "vocab": {token: id for id, token in enumerate(VOCAB)},
            "merges": [" ".join(s) for s in SYLLABLES] + [f"Ġ {s}" for s in SYLLABLES],
        },
    }


def tiny_model(arch: type[gpt2.Model] | type[llama.Model]) -> gpt2.Model | llama.Model:
    """Returns the model of an architecture. NumPy gives the same weights on every platform."""
    rng = np.random.default_rng(SEEDS[arch])
    model = arch(arch.Config.from_json(CONFIGS[arch]), 0, LAYERS)
    state = {}
    for name, t in model.state_dict().items():
        if t.ndim == 1:
            w = np.full(t.shape, 0 if name.endswith("bias") else SCALES.get(name, 1), np.float32)
        else:
            w = rng.random(t.shape, np.float32) * 2 - 1
            w *= SCALES.get(name, 3 / t.shape[1] ** 0.5)
        if name in ("wte.weight", "embed_tokens.weight"):
            # The head is tied to these rows, so small ones make end-of-text and
            # raw bytes unlikely.
            w[:FIRST_SYLLABLE] *= 0.2
        state[name] = torch.from_numpy(w)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def save_model(model: gpt2.Model | llama.Model, config: dict, dir: Path, files: int = 1) -> None:
    """Writes the weights and the config as the published repository of the model has them."""
    weights = {
        model.stored_name(name): (t.T if name.endswith(model.transposed) else t)
        .contiguous()
        .clone()
        for name, t in model.state_dict().items()
    }
    if files == 1:
        save_file(weights, dir / "model.safetensors")
    else:
        weight_map = {}
        for i, names in enumerate(np.array_split(list(weights), files), 1):
            file = f"model-{i:05}-of-{files:05}.safetensors"
            save_file({str(name): weights[name] for name in names}, dir / file)
            weight_map |= {str(name): file for name in names}
        index = {"metadata": {}, "weight_map": weight_map}
        (dir / "model.safetensors.index.json").write_text(json.dumps(index))
    (dir / "config.json").write_text(json.dumps(config))


def write_hub(root: Path) -> None:
    """Fills root, for use as HF_HUB_CACHE, with every model that a worker can load."""
    for arch, repo, revision, weights in MODELS.values():
        snapshot = root / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
        snapshot.mkdir(parents=True, exist_ok=True)
        files = 3 if weights.endswith(".index.json") else 1
        save_model(tiny_model(arch), CONFIGS[arch], snapshot, files)
        (snapshot / "tokenizer.json").write_text(json.dumps(tokenizer()), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: tiny_hub.py DIR")
    write_hub(Path(sys.argv[1]))
