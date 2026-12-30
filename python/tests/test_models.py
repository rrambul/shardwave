"""Both models on small random weights. Nothing is downloaded."""

import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest
import tiny_hub
import torch
from safetensors.torch import load_file, save_file
from tiny_hub import save_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from wire import request

from shardwave_worker import attention, gpt2, llama
from shardwave_worker.load import DTYPES, MODELS, load, load_files, pick_device
from shardwave_worker.protocol import ErrorCode, RequestError
from shardwave_worker.stages import MAX_SESSIONS, LayerStage, Matmul

CPU = torch.device("cpu")
LAYERS = 4
SPLIT = 2
INF, NAN = float("inf"), float("nan")
PROMPT = np.array([[3, 1, 4, 1, 5, 9, 2, 6]])

CONFIGS = {
    gpt2.Model: {
        "vocab_size": 32,
        "n_positions": 16,
        "n_embd": 24,
        "n_layer": LAYERS,
        "n_head": 3,
        "layer_norm_epsilon": 1e-5,
        "eos_token_id": 31,
    },
    llama.Model: {
        "vocab_size": 32,
        "max_position_embeddings": 16,
        "hidden_size": 24,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "intermediate_size": 40,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000,
        "tie_word_embeddings": True,
        "eos_token_id": 31,
    },
}


@pytest.fixture(scope="module", params=CONFIGS, ids=["gpt2", "llama"])
def arch(request):
    return request.param


@pytest.fixture(scope="module")
def full(arch):
    torch.manual_seed(0)
    model = arch(arch.Config.from_json(CONFIGS[arch]), 0, LAYERS)
    return model.eval().requires_grad_(False)


def part(full, first, last, **kwargs):
    """Returns a stage that holds the matching slice of the full model's weights."""
    model = type(full)(full.cfg, first, last)
    weights = full.state_dict()
    model.load_state_dict({name: weights[name] for name in model.state_dict()})
    return LayerStage(model.eval().requires_grad_(False), CPU, **kwargs)


def run(stages, tokens, **kwargs):
    x = tokens
    for stage in stages:
        x, nanos = stage(request("", x, **kwargs))
        assert nanos > 0
    return x


# The scores of the first eight syllables, from GPT2LMHeadModel and LlamaForCausalLM of
# transformers 4.57.0 with the files that save_model writes for these models.
REFERENCE = {
    gpt2.Model: [4.91862, -4.3023, -6.29626, -0.09754, 5.02747, 0.79918, -5.815, 5.1662],
    llama.Model: [0.61411, -2.4894, -0.49073, -0.82052, -3.8962, -2.76132, 3.25085, 4.90791],
}
UNTIED_REFERENCE = [0.6054, 0.803, -0.78774, 1.30245, -5.34371, -0.0873, 1.0946, -0.01568]


def test_scores_equal_the_reference(arch):
    stage = LayerStage(tiny_hub.tiny_model(arch), CPU)
    scores = run([stage], np.array([[3, 250, 301, 199, 370, 257, 222, 310]]))[0]
    got = scores[tiny_hub.FIRST_SYLLABLE :][:8]
    np.testing.assert_allclose(got, REFERENCE[arch], rtol=0, atol=1e-4)


def untied_model():
    """Returns the tiny Llama model with an output layer of its own."""
    config = tiny_hub.CONFIGS[llama.Model] | {"tie_word_embeddings": False}
    cfg = llama.Config.from_json(config)
    head = np.random.default_rng(1).random((cfg.vocab, cfg.hidden), np.float32) - 0.5
    weights = tiny_hub.tiny_model(llama.Model).state_dict()
    model = llama.Model(cfg, 0, cfg.layers)
    model.load_state_dict(weights | {"lm_head.weight": torch.from_numpy(head)})
    return model.eval().requires_grad_(False), config


def test_untied_output_layer(tmp_path):
    model, config = untied_model()
    save_model(model, config, tmp_path)
    stored = load_file(tmp_path / "model.safetensors")
    assert {"lm_head.weight", "model.embed_tokens.weight"} <= stored.keys()  # as published
    (tmp_path / "tokenizer.json").write_text(json.dumps(tiny_hub.tokenizer()), encoding="utf-8")
    halves = [
        load_files("m", llama.Model, tmp_path.joinpath, first, last, CPU)[0][f"m/{first}:{last}"]
        for first, last in [(0, SPLIT), (SPLIT, LAYERS)]
    ]
    held = [stage.model.state_dict().keys() for stage in halves]
    assert [("embed_tokens.weight" in h, "lm_head.weight" in h) for h in held] == [
        (True, False),
        (False, True),
    ]
    tokens = np.array([[3, 250, 301, 199, 370, 257, 222, 310]])
    got = run(halves, tokens)
    np.testing.assert_allclose(got, run([LayerStage(model, CPU)], tokens), rtol=0, atol=1e-5)
    first_syllables = got[0][tiny_hub.FIRST_SYLLABLE :][:8]
    np.testing.assert_allclose(first_syllables, UNTIED_REFERENCE, rtol=0, atol=1e-4)


def test_embedding_is_untied_by_default():
    config = {k: v for k, v in CONFIGS[llama.Model].items() if k != "tie_word_embeddings"}
    assert not llama.Config.from_json(config).tied


def test_two_stages_equal_one(full):
    halves = [part(full, 0, SPLIT), part(full, SPLIT, LAYERS)]
    assert halves[0](request("", PROMPT))[0].shape == (1, 8, 24)
    want = run([part(full, 0, LAYERS)], PROMPT)
    assert want.shape == (1, 32)
    np.testing.assert_array_equal(run(halves, PROMPT), want)


@pytest.mark.parametrize("steps", [[8], [5, 1, 1, 1], [3, 4, 1], [1] * 8])
def test_cached_equals_uncached(full, steps):
    stages = [part(full, 0, SPLIT), part(full, SPLIT, LAYERS)]
    pos = 0
    for n in steps:
        got = run(stages, PROMPT[:, pos : pos + n], pos=pos)
        pos += n
        want = run(stages, PROMPT[:, :pos])
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_order_of_tokens_matters(full):
    stage = part(full, 0, LAYERS)
    swapped = PROMPT[:, [1, 0, *range(2, 8)]]
    assert np.abs(run([stage], PROMPT) - run([stage], swapped)).max() > 1e-4


def test_cache_position_must_match(full):
    stage = part(full, 0, LAYERS)
    stage(request("", PROMPT, pos=0))
    for session, pos in [(b"s" * 16, 7), (b"s" * 16, 9), (b"t" * 16, 8)]:
        with pytest.raises(RequestError) as e:
            stage(request("", PROMPT[:, :1], session=session, pos=pos))
        assert e.value.code == ErrorCode.CACHE_MISS
    # The refusals left the session usable, and position 0 starts it over.
    stage(request("", PROMPT[:, :1], pos=8))
    stage(request("", PROMPT[:, :2], pos=0))
    stage(request("", PROMPT[:, :1], pos=2))


def test_cache_grows_in_place(full, monkeypatch):
    monkeypatch.setattr(attention, "ROOM", 2)
    stage = part(full, 0, LAYERS)
    buffers = []
    for pos, n in [(0, 3), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)]:
        got = run([stage], PROMPT[:, pos : pos + n], pos=pos)
        want = run([stage], PROMPT[:, : pos + n])
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
        buffers.append(stage.sessions[b"s" * 16][0].k)
    assert [b.shape[2] for b in buffers] == [3, 6, 6, 6, 9, 9]
    assert buffers[1].data_ptr() == buffers[3].data_ptr()


def test_failed_pass_keeps_the_session(full):
    stage = part(full, 0, LAYERS)
    stage(request("", PROMPT[:, :6], pos=0))
    stage(request("", PROMPT[:, 6:7], pos=6))
    hook = stage.model.register_forward_hook(lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        stage(request("", PROMPT[:, :1], pos=7))  # has written another token to the cache
    hook.remove()
    got = run([stage], PROMPT[:, 7:], pos=7)
    np.testing.assert_allclose(got, run([stage], PROMPT), rtol=1e-5, atol=1e-5)


def test_release_and_uncached_requests_keep_nothing(full):
    stage = part(full, 0, LAYERS)
    stage(request("", PROMPT))
    assert not stage.sessions
    stage(request("", PROMPT, pos=0))
    stage.release(b"unknown session!")
    assert len(stage.sessions) == 1
    stage.release(b"s" * 16)
    with pytest.raises(RequestError) as e:
        stage(request("", PROMPT[:, :1], pos=8))
    assert e.value.code == ErrorCode.CACHE_MISS


def test_nodes_admit_no_more_sessions_than_a_worker_keeps():
    serve = Path(__file__).parents[2] / "internal" / "node" / "serve.go"
    limit = re.search(r"maxSessions\s*= (\d+)", serve.read_text())
    assert limit and int(limit[1]) == MAX_SESSIONS


def test_least_recently_used_session_is_evicted(full):
    stage = part(full, 0, LAYERS, max_sessions=2)
    a, b, c = (bytes([i]) * 16 for i in range(3))
    stage(request("", PROMPT[:, :1], session=a, pos=0))
    stage(request("", PROMPT[:, :1], session=b, pos=0))
    stage(request("", PROMPT[:, :1], session=a, pos=1))
    stage(request("", PROMPT[:, :1], session=c, pos=0))
    assert set(stage.sessions) == {a, c}
    with pytest.raises(RequestError) as e:
        stage(request("", PROMPT[:, :1], session=b, pos=1))
    assert e.value.code == ErrorCode.CACHE_MISS


@pytest.mark.parametrize(
    ("value", "pos"),
    [
        ([[32]], None),  # outside the vocabulary
        ([[-1]], None),
        ([[1] * 17], None),  # longer than the context
        ([[1] * 9], 8),
        ([[]], None),
        ([1], None),
        ([[1], [2]], None),
        ([[1.0]], None),
    ],
)
def test_bad_tokens_are_refused(full, value, pos):
    stage = part(full, 0, LAYERS)
    stage(request("", PROMPT, pos=0))
    dtype = np.float32 if value == [[1.0]] else np.int64
    with pytest.raises(RequestError) as e:
        stage(request("", np.array(value, dtype), pos=pos))
    assert e.value.code == ErrorCode.INTERNAL


def test_bad_activations_are_refused(full):
    stage = part(full, SPLIT, LAYERS)
    for value in [PROMPT, np.zeros((1, 2, 23), np.float32), np.zeros((2, 2, 24), np.float32)]:
        with pytest.raises(RequestError):
            stage(request("", value))


@pytest.mark.parametrize("first", [0, SPLIT])
def test_next_is_the_token_with_the_largest_logit(full, first):
    before = [part(full, 0, SPLIT)] if first else []
    last = part(full, first, LAYERS)
    pos = 0
    for n, pick in [(5, True), (1, False), (2, True)]:  # both ways share one cache
        req = request("", run(before, PROMPT[:, pos : pos + n], pos=pos), pos=pos)
        got, nanos = last.next(req) if pick else last(req)
        pos += n
        logits = run([*before, last], PROMPT[:, :pos])
        if pick:
            assert (got.dtype, got.tolist()) == (np.int64, [logits.argmax()])
            assert nanos > 0


@pytest.mark.parametrize(
    ("logits", "want"),
    [
        ([1, 3, 3, 2], 1),
        ([-INF, -7, -7], 1),
        ([1, NAN, 3], "nan"),
        ([NAN, 1, INF], "nan"),
        ([1, INF], "inf"),
        ([-INF, -INF], "-inf"),
    ],
)
def test_next_follows_the_rules_of_the_go_sampler(full, logits, want):
    stage = part(full, SPLIT, LAYERS)
    stage.model.register_forward_hook(lambda _m, _x, out: (torch.tensor([logits]), out[1]))
    req = request("", np.zeros((1, 1, 24), np.float32))
    if isinstance(want, int):
        assert stage.next(req)[0].tolist() == [want]
        return
    with pytest.raises(RequestError, match=f"the largest logit is {want}$"):
        stage.next(req)


def test_next_needs_the_last_layer(full):
    with pytest.raises(RequestError, match="ends at layer 2 of 4"):
        part(full, 0, SPLIT).next(request("", PROMPT))


def test_position_needs_a_cache(full):
    req = request("", PROMPT)
    with pytest.raises(RequestError):
        part(full, 0, LAYERS)(type(req)(1, req.session, False, 1, "", PROMPT))


@pytest.fixture
def repo(full, tmp_path):
    """Writes the full model as its published repository would."""
    save_model(full, CONFIGS[type(full)], tmp_path)
    words = {f"w{i}": i for i in range(31)} | {"[end]": 31}
    tokenizer = Tokenizer(WordLevel(words, unk_token="[end]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    return lambda file: tmp_path / file


def test_loaded_stages_equal_the_saved_model(full, repo):
    arch = type(full)
    first, _ = load_files("m", arch, repo, 0, SPLIT, CPU)
    second, _ = load_files("m", arch, repo, SPLIT, LAYERS, CPU)
    text = {"m/0:2/encode", "m/0:2/decode", "m/0:2/eos"}
    assert set(first) == {"m/0:2", "m/0:2/next", "m/0:2/device"} | text
    assert set(second) == {"m/2:4", "m/2:4/next", "m/2:4/device"}
    whole = load_files("m", arch, repo, 0, LAYERS, CPU)[0]["m/0:4"]
    for name, weights in full.state_dict().items():
        assert torch.equal(whole.model.state_dict()[name], weights), name
    # Not against full: where weights lie in memory can change the rounding.
    got = run([first["m/0:2"], second["m/2:4"]], PROMPT)
    np.testing.assert_array_equal(got, run([whole], PROMPT))


def test_loaded_next_shares_the_cache(full, repo):
    stages, release = load_files("m", type(full), repo, 0, LAYERS, CPU)
    whole, pick = stages["m/0:4"], stages["m/0:4/next"]
    whole(request("", PROMPT[:, :5], pos=0))
    token, _ = pick(request("", PROMPT[:, 5:], pos=5))
    assert token.tolist() == [run([whole], PROMPT).argmax()]
    release(b"s" * 16)
    with pytest.raises(RequestError) as e:
        pick(request("", PROMPT[:, :1], pos=8))
    assert e.value.code == ErrorCode.CACHE_MISS


def test_bf16_weights_are_loaded_as_f32(full, repo, tmp_path):
    # Replaces the F32 weights that repo wrote. Converted in place, hence the copy.
    save_model(copy.deepcopy(full).to(torch.bfloat16), CONFIGS[type(full)], tmp_path)
    stages, _ = load_files("m", type(full), repo, 0, LAYERS, CPU)
    stage = stages["m/0:4"]
    assert {t.dtype for t in stage.model.state_dict().values()} == {torch.float32}
    assert run([stage], PROMPT).dtype == np.float32


def test_bf16_stages_split_like_f32(full, repo, monkeypatch):
    monkeypatch.setattr(
        "shardwave_worker.load.hf_hub_download", lambda _repo, file, revision: repo(file)
    )
    name = next(name for name, (arch, *_) in MODELS.items() if arch is type(full))

    def loaded(first, last):
        stages, _ = load(name, first, last, CPU, DTYPES["bf16"])
        return stages[f"{name}/{first}:{last}"]

    whole, halves = loaded(0, LAYERS), [loaded(0, SPLIT), loaded(SPLIT, LAYERS)]
    pos = 0
    for n in (5, 1, 2):
        tokens = PROMPT[:, pos : pos + n]
        activations = run(halves[:1], tokens, pos=pos)
        got, want = run(halves[1:], activations, pos=pos), run([whole], tokens, pos=pos)
        assert activations.dtype == got.dtype == want.dtype == np.float32
        np.testing.assert_array_equal(got, want)
        pos += n
    # Rounding moves these logits by up to 0.1, swapping two tokens by more than 0.4.
    np.testing.assert_allclose(want, run([part(full, 0, LAYERS)], PROMPT), rtol=0, atol=0.2)
    for stage in (whole, *halves):
        assert {t.dtype for t in stage.model.state_dict().values()} == {torch.bfloat16}
        cache = stage.sessions[b"s" * 16]
        assert {t.dtype for kv in cache for t in (kv.k, kv.v)} == {torch.bfloat16}


def test_rotation_is_rounded_once():
    torch.manual_seed(0)
    x = torch.randn(1, 6, 8, 4, dtype=torch.bfloat16)
    cfg = llama.Config.from_json(CONFIGS[llama.Model])
    rope = llama.rope_angles(cfg, 1000, 8, CPU)
    # bf16 has no odd numbers above 256, so positions in that type would collide.
    np.testing.assert_allclose(rope[0][:, 0], np.cos(np.arange(1000, 1008)), atol=1e-4)
    got = llama.rotate(x, rope)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, llama.rotate(x.float(), rope).bfloat16())


def test_rope_scaling_is_refused():
    config = CONFIGS[llama.Model]
    llama.Config.from_json(config | {"rope_scaling": None})
    with pytest.raises(ValueError, match=r"^rope_scaling is not supported: .*llama3"):
        llama.Config.from_json(config | {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}})


def test_other_activations_are_refused():
    config = CONFIGS[llama.Model]
    llama.Config.from_json(config | {"hidden_act": "silu"})
    with pytest.raises(ValueError, match=r"^hidden_act is not supported: gelu"):
        llama.Config.from_json(config | {"hidden_act": "gelu"})


def test_unknown_weights_are_refused(full, repo):
    arch, path = type(full), repo("model.safetensors")
    weights = load_file(path)
    ignored = {f"h.{i}{suffix}": torch.ones(1) for i in range(LAYERS) for suffix in arch.ignored}
    save_file(weights | ignored, path)
    load_files("m", arch, repo, 0, LAYERS, CPU)

    # Also when the tensor belongs to a layer of another stage.
    save_file(weights | {arch.stored_name(f"x.{LAYERS - 1}.q_norm.weight"): torch.ones(1)}, path)
    for first, last in [(0, SPLIT), (SPLIT, LAYERS)]:
        with pytest.raises(ValueError, match=r"^1 tensors are not supported, such as .*q_norm"):
            load_files("m", arch, repo, first, last, CPU)


@pytest.fixture
def sharded(full, repo, tmp_path):
    """Returns the fetch function of a model in five files, and the names it was asked for."""
    save_model(full, CONFIGS[type(full)], tmp_path, files=5)
    (tmp_path / "model.safetensors").unlink()
    asked = []

    def fetch(file):
        asked.append(file)
        return repo(file)

    return fetch, asked


INDEX = "model.safetensors.index.json"


def test_several_files_equal_one(full, repo, sharded, tmp_path):
    arch, (fetch, _) = type(full), sharded
    whole = load_files("m", arch, fetch, 0, LAYERS, CPU, weights=INDEX)[0]["m/0:4"]
    for name, weights in full.state_dict().items():
        assert torch.equal(whole.model.state_dict()[name], weights), name
    halves = [
        load_files("m", arch, fetch, first, last, CPU, weights=INDEX)[0][f"m/{first}:{last}"]
        for first, last in [(0, SPLIT), (SPLIT, LAYERS)]
    ]
    save_model(full, CONFIGS[arch], tmp_path)
    one = load_files("m", arch, repo, 0, LAYERS, CPU)[0]["m/0:4"]
    want = run([one], PROMPT)
    # Where weights lie in memory can change the rounding.
    np.testing.assert_allclose(run([whole], PROMPT), want, rtol=0, atol=1e-5)
    np.testing.assert_allclose(run(halves, PROMPT), want, rtol=0, atol=1e-5)


def test_stage_fetches_only_its_files(full, sharded):
    arch, (fetch, asked) = type(full), sharded
    files = json.loads(fetch(INDEX).read_text())["weight_map"]
    for first, last in [(0, 1), (1, 2), (3, LAYERS)]:
        asked.clear()
        stages, _ = load_files("m", arch, fetch, first, last, CPU, weights=INDEX)
        held = stages[f"m/{first}:{last}"].model.state_dict()
        got = [file for file in asked if file.endswith(".safetensors")]
        assert sorted(got) == sorted({files[arch.stored_name(name)] for name in held})
        assert len(got) < 5


def test_missing_weights_are_named(full, sharded):
    arch, (fetch, asked) = type(full), sharded
    path = fetch(INDEX)
    index = json.loads(path.read_text())
    gone = next(name for name in index["weight_map"] if ".1." in name)
    del index["weight_map"][gone]
    path.write_text(json.dumps(index))
    asked.clear()
    with pytest.raises(ValueError, match=rf"^1 tensors are missing in .*{re.escape(gone)}$"):
        load_files("m", arch, fetch, 0, SPLIT, CPU, weights=INDEX)
    assert asked == ["config.json", INDEX]  # before it downloads any weights


def test_unknown_weights_that_the_index_omits_are_refused(full, sharded):
    arch, (fetch, _) = type(full), sharded
    path = fetch("model-00005-of-00005.safetensors")
    save_file(load_file(path) | {arch.stored_name("x.3.q_norm.weight"): torch.ones(1)}, path)
    with pytest.raises(ValueError, match=r"^1 tensors are not supported, such as .*q_norm"):
        load_files("m", arch, fetch, 0, LAYERS, CPU, weights=INDEX)


def test_load_uses_the_weights_of_the_model(full, sharded, monkeypatch):
    fetch, asked = sharded
    monkeypatch.setitem(MODELS, "m", (type(full), "owner/m", "commit", INDEX))
    monkeypatch.setattr(
        "shardwave_worker.load.hf_hub_download", lambda _repo, file, revision: fetch(file)
    )
    load("m", 0, 1, CPU)
    assert INDEX in asked


def test_stage_holds_only_its_layers(full, repo):
    stages, _ = load_files("m", type(full), repo, 1, 2, CPU)
    names = list(stages["m/1:2"].model.state_dict())
    assert names
    assert all(".1." in name for name in names)


def test_layers_must_exist(full, repo):
    for first, last in [(0, LAYERS + 1), (2, 2), (-1, 2)]:
        with pytest.raises(ValueError, match="layers"):
            load_files("m", type(full), repo, first, last, CPU)


def test_text_stages(full, repo):
    stages, _ = load_files("m", type(full), repo, 0, 1, CPU)

    def text(s):
        return np.frombuffer(s, np.uint8)

    ids, _ = stages["m/0:1/encode"](request("", text(b"w3 w1 w4")))
    assert ids.dtype == np.int64
    assert ids.tolist() == [[3, 1, 4]]
    assert stages["m/0:1/encode"](request("", text(b"")))[0].shape == (1, 0)
    assert stages["m/0:1/decode"](request("", ids))[0].tobytes() == b"w3 w1 w4"
    assert stages["m/0:1/eos"](request("", text(b"")))[0].tolist() == [31]
    for name, value in [("encode", text(b"\xff")), ("encode", ids), ("decode", ids + 31)]:
        with pytest.raises(RequestError):
            stages[f"m/0:1/{name}"](request("", value))


def test_matmul_matches_its_definition():
    x = np.array([[1, -2, 3], [0, 5, -7]], np.float32)
    for layer in (0, 1, 9):
        w = [[((r * 3 + c + layer) % 7 - 3) / 4 for c in range(3)] for r in range(3)]
        got, _ = Matmul(layer, CPU)(request("", x))
        np.testing.assert_array_equal(got, (x.astype(np.float64) @ w).astype(np.float32))


def test_matmul_refuses_bad_input():
    for shape in [(2,), (1, 0), (1, 1025)]:
        with pytest.raises(RequestError):
            Matmul(0, CPU)(request("", np.zeros(shape, np.float32)))


def test_load_refuses_unknown_work():
    for name, first, last in [("matmul", 0, 2), ("gpt5", 0, 1)]:
        with pytest.raises(ValueError, match=r"exactly one|unknown model"):
            load(name, first, last, CPU)


def set_present(monkeypatch, cuda, mps):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "want"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_picks_the_fastest_device_present(monkeypatch, cuda, mps, want):
    set_present(monkeypatch, cuda, mps)
    assert pick_device("auto") == torch.device(want)


@pytest.mark.parametrize("name", ["cuda", "mps"])
def test_named_device_must_be_present(monkeypatch, name):
    set_present(monkeypatch, cuda=name == "cuda", mps=name == "mps")
    assert pick_device(name) == torch.device(name)
    # Only the named device is missing, so asking about the other one would not raise.
    set_present(monkeypatch, cuda=name != "cuda", mps=name != "mps")
    with pytest.raises(ValueError, match=f"^device {name} is not available on this machine$"):
        pick_device(name)


def test_cpu_is_always_present(monkeypatch):
    set_present(monkeypatch, cuda=False, mps=False)
    assert pick_device("cpu") == CPU
