import weakref

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from src.models.w4a16 import quantize_model, restore_model, save_checkpoint, targets
from src.quantization.int4 import dequantize_torch, quantize_torch
from src.quantization.linear import QuantLinear


def tiny_model():
    config = Qwen3VLConfig(
        text_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=28,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         vocab_size=64, tie_word_embeddings=True,
                         rope_scaling=dict(rope_type="default", mrope_section=[2, 1, 1])),
        vision_config=dict(depth=1, hidden_size=16, num_heads=2, intermediate_size=32,
                           out_hidden_size=16, deepstack_visual_indexes=[]),
        tie_word_embeddings=True, attn_implementation="sdpa",
    )
    return Qwen3VLForConditionalGeneration(config).eval().bfloat16()


@pytest.fixture
def cpu_pack(monkeypatch):
    def from_linear(cls, layer, group_size):
        return cls(quantize_torch(layer.weight, group_size)).eval()

    monkeypatch.setattr(QuantLinear, "from_linear", classmethod(from_linear))


@pytest.mark.parametrize("scope,count", [
    ("linear", 1), ("block", 7), ("mlp", 84), ("attention", 112), ("all", 196),
])
def test_scope_and_storage(cpu_pack, scope, count):
    model = tiny_model()
    vision = model.model.visual
    shared = model.lm_head.weight
    old = {name: weakref.ref(model.get_submodule(name).weight) for name in targets("all")}
    info = quantize_model(model, scope, 128)
    assert len(info["replaced"]) == count
    assert set(info["replaced"]) == {name for name, w in old.items() if w() is None}
    assert set(targets("mlp")).isdisjoint(targets("attention"))
    assert all(".mlp." in p for p in targets("mlp"))
    assert all(".self_attn." in p for p in targets("attention"))
    assert shared is model.get_input_embeddings().weight is model.lm_head.weight
    assert model.model.visual is vision
    assert info["weight_bytes"] == sum(t.nbytes for name, t in model.state_dict().items()
                                       if name != "lm_head.weight")


@pytest.mark.parametrize("scope,group", [("mlp", 128), ("mlp", 64), ("all", 64)])
def test_round_trip_without_bf16_checkpoint(tmp_path, cpu_pack, scope, group):
    model = tiny_model()
    spec = dict(id="test", revision="v1")
    attention = {name: model.get_submodule(name).weight.detach().clone()
                 for name in targets("attention")} if scope == "mlp" else {}
    quantize_model(model, scope, group)
    path = tmp_path / "test.pt"
    save_checkpoint(path, model, spec, scope, group)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, spec, scope, group)
    with pytest.raises(ValueError, match="Incompatible"):
        restore_model(path, spec, scope, 32, "sdpa", "cpu")
    restored = restore_model(path, spec, scope, group, "sdpa", "cpu")
    assert not restored.training
    assert restored.get_input_embeddings().weight is restored.lm_head.weight
    assert restored.config.text_config._attn_implementation == "sdpa"
    assert restored.config.vision_config._attn_implementation == "sdpa"
    for name, before in attention.items():
        layer = restored.get_submodule(name)
        assert isinstance(layer, nn.Linear) and layer.weight.dtype == torch.bfloat16
        torch.testing.assert_close(layer.weight, before, atol=0, rtol=0)
    rotary = restored.model.language_model.rotary_emb
    assert rotary.original_inv_freq is rotary.inv_freq
    torch.testing.assert_close(model.state_dict(), restored.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(dict(model.named_buffers()), dict(restored.named_buffers()),
                               atol=0, rtol=0)


def test_preflight_before_replacing_any_layer(cpu_pack):
    model = tiny_model()
    model.model.language_model.layers[-1].self_attn.o_proj = nn.Linear(16, 16)
    with pytest.raises(ValueError, match="o_proj"):
        quantize_model(model)
    assert not any(isinstance(m, QuantLinear) for m in model.modules())


def test_buffer_reassignment_and_rejections():
    w = torch.ones(5, 131, dtype=torch.bfloat16)
    layer = QuantLinear(quantize_torch(w))
    assert not list(layer.parameters()) and set(layer.state_dict()) == {"packed", "scales"}
    replacement = QuantLinear(quantize_torch(-w))
    layer.load_state_dict(replacement.state_dict(), assign=True)
    assert torch.equal(layer.weight_int4.packed, replacement.packed)
    for bad in (w.float(), w.view(-1), w.T, torch.tensor(0)):
        with pytest.raises(ValueError, match="BF16 input"):
            layer(bad)
    with pytest.raises(ValueError, match="G=128"):
        QuantLinear(quantize_torch(w, 32))
    with pytest.raises(ValueError, match="bias-free"):
        QuantLinear.from_linear(nn.Linear(4, 3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
@pytest.mark.parametrize("group", [128, 64])
@torch.inference_mode()
def test_cuda_linear_prefill_decode_and_strides(group):
    projection = nn.Linear(131, 65, bias=False, device="cuda", dtype=torch.bfloat16)
    layer = QuantLinear.from_linear(projection, group)
    ref = dequantize_torch(quantize_torch(projection.weight, group))
    rng = torch.Generator(device="cuda").manual_seed(2026)
    for shape in [(131,), (1, 131), (1, 1, 131), (2, 17, 131), (2, 3, 5, 131)]:
        x = torch.randn(*shape, 2, generator=rng, device="cuda").bfloat16()[..., 0]
        y = layer(x)
        assert y.shape == (*shape[:-1], 65) and y.dtype == torch.bfloat16
        torch.testing.assert_close(y, F.linear(x.float(), ref.float()).bfloat16(),
                                   atol=1e-3, rtol=1e-2)


def test_invalid_answer_affects_accuracy_but_not_paired_time():
    from scripts.compare_budgets import paired_delta
    from scripts.summarize_w4a16 import paired_inputs
    from src.evaluation.screenspot import Task

    tasks = [Task(f"web-{i:04}", "same", "a.png", 100, 100, "web", "text", "site", "click",
                  (0, 0, 10, 10)) for i in range(2)]
    base = [dict(id=t.id, response="[20, 30]", status="ok", action_ms=10, input_wh=[100, 100],
                 resized_wh=[96, 96], visual_tokens=9, prompt_tokens=400) for t in tasks]
    new = [dict(base[0], response="bad", action_ms=2), dict(base[1], action_ms=16)]
    _, ref = paired_inputs(tasks, [base])
    _, series = paired_inputs(tasks, [new])
    assert series[0][tasks[0].id] == (0, None)
    result = paired_delta([[t.id for t in tasks]], ref, series, samples=10, timed_ids={tasks[1].id})
    assert result["hit_pp"] == -50 and result["action_ms"] == 6
    with pytest.raises(ValueError, match="Input changed"):
        paired_inputs(tasks, [base, [new[0], dict(new[1], resized_wh=[64, 128])]])
    with pytest.raises(ValueError, match="task order"):
        paired_inputs(tasks, [new[::-1]])


def test_quality_comparison_groups_screens_and_counts_only_first_pass():
    from scripts.compare_budgets import paired_delta

    # The first screenshot has two opposite changes. They must be resampled together.
    ref = {"a": (1, 1), "b": (0, 1), "c": (0, None)}
    variant = {"a": (0, None), "b": (1, 1), "c": (1, 1)}
    delta = paired_delta([["a", "b"], ["c"]], [ref, variant], [variant],
                         samples=100, quality_only=True)
    assert delta == {"hit_pp": 100 / 3, "hit_pp_low": 0, "hit_pp_high": 100}


@pytest.mark.parametrize("mode,device", [
    ("split", "cpu"),
    pytest.param("graph", "cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA Graphs require CUDA")),
])
@torch.inference_mode()
def test_decode_blocks_preserve_dynamic_cache_and_repeated_requests(mode, device):
    from src.models.decode import prepare_decode

    model = tiny_model().to(device)
    language = model.model.language_model
    language.layers = language.layers[:2]

    def request(length):
        prompt = torch.arange(length, device=device)[None]
        cache = None
        outputs = []
        for ids in (prompt, prompt[:, 1:2], prompt[:, 2:3]):
            result = language(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            outputs.append(result.last_hidden_state.clone())
        assert cache.get_seq_length() == length + 2
        return outputs + [t.clone() for layer in cache.layers[:2] for t in (layer.keys, layer.values)]

    expected = [request(n) for n in (4, 7)]
    settings = prepare_decode(model, mode)
    assert settings == dict(blocks=2, graphs=4 if mode == "graph" else 0)
    actual = [request(n) for n in (4, 7)]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert [m.steps for m in language.layers] == [4, 4]
    with pytest.raises(ValueError, match="fresh"):
        prepare_decode(model, mode)
