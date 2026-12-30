"""Independent FP32 CPU reference. Run from the project root."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "smollm2"
root = Path(json.loads(Path("models/registry.json").read_text())[model]["directory"])
config = json.loads((root / "config.json").read_text())
heads = config["num_attention_heads"]
kv_heads = config["num_key_value_heads"]
dim = config["hidden_size"] // heads
torch.set_num_threads(4)


def load_weights():
    weights = {}
    with (root / "model.safetensors").open("rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        base = file.tell()
        for name, info in header.items():
            if name == "__metadata__":
                continue
            assert info["dtype"] == "BF16"
            start, end = info["data_offsets"]
            file.seek(base + start)
            data = torch.frombuffer(bytearray(file.read(end - start)), dtype=torch.bfloat16)
            weights[name] = data.reshape(info["shape"]).float()
    return weights


def norm(x, weight):
    return F.rms_norm(x, (x.shape[-1],), weight, config["rms_norm_eps"])


def rotate(x):
    # Multiplying complex pairs by a unit phasor implements rotate-half.
    pairs = torch.complex(*x.chunk(2, dim=-1))
    frequency = config["rope_theta"] ** (-torch.arange(0, dim, 2).float() / dim)
    angle = torch.outer(torch.arange(x.shape[1]).float(), frequency)
    rotated = pairs * torch.polar(torch.ones_like(angle), angle)
    return torch.cat([rotated.real, rotated.imag], dim=-1)


def layer(x, weights, index):
    prefix = f"model.layers.{index}."
    y = norm(x, weights[prefix + "input_layernorm.weight"])
    attention = prefix + "self_attn."
    q, k, v = [
        F.linear(y, weights[attention + name + "_proj.weight"],
                 weights.get(attention + name + "_proj.bias"))
        .reshape(len(x), count, dim).transpose(0, 1)
        for name, count in [("q", heads), ("k", kv_heads), ("v", kv_heads)]
    ]
    context = F.scaled_dot_product_attention(
        rotate(q), rotate(k), v, is_causal=True, enable_gqa=True)
    residual = x + F.linear(context.transpose(0, 1).reshape_as(x),
                            weights[attention + "o_proj.weight"])
    y = norm(residual, weights[prefix + "post_attention_layernorm.weight"])
    mlp = prefix + "mlp."
    gate = F.silu(F.linear(y, weights[mlp + "gate_proj.weight"]))
    up = F.linear(y, weights[mlp + "up_proj.weight"])
    return residual + F.linear(gate * up, weights[mlp + "down_proj.weight"])


def compare(name, reference, tolerance=1e-4):
    data = bytearray(Path(f"build/{name}.bin").read_bytes())
    actual = torch.frombuffer(data, dtype=torch.float32).reshape_as(reference)
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    error = (actual - reference).abs()
    print(name, "max", error.max().item(), "mean", error.mean().item())
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
    return actual


def forward(ids, weights, inspect=False):
    x = weights["model.embed_tokens.weight"][ids]
    layers = config["num_hidden_layers"]
    for index in range(layers):
        x = layer(x, weights, index)
        if inspect and index in (0, layers // 2, layers - 1):
            # Allow accumulated FP32 reduction error across the residual stack.
            compare(f"hidden{index}", x, 1e-4 if index == 0 else 2e-3)
    x = norm(x, weights["model.norm.weight"])
    head = "model.embed_tokens.weight" if config["tie_word_embeddings"] else "lm_head.weight"
    logits = F.linear(x[-1:], weights[head])
    if inspect:
        compare("final_norm", x, 5e-4)
        actual = compare("logits", logits, 5e-4)
        top = logits.topk(5).indices
        print("Top IDs", top.tolist())
        assert torch.equal(top, actual.topk(5).indices)
    return logits[0]


def verify_generation(weights, cache, kernels):
    import generate
    from generate import encode, request, start_engine
    generate.select_model(model)
    tokenizer = generate.tokenizer
    prompts = [("I love CUDA", False), ("What is artificial intelligence?", True),
               ("The capital of France is", False), ("Once upon a time", False),
               ("Reply with just the number 4.", True),
               ("What is 2+2?", True)]
    with start_engine(cache, 256, kernels, model) as engine:
        info = json.loads(engine.stdout.readline())
        print(info)
        if model in ("smollm2", "qwen"):
            assert tokenizer.token_to_id("<|im_end|>") in info["eos"]
        assert request(engine, [57] * info["limit"], 1)["reason"] == "context"
        assert request(engine, [57], 0)["ids"] == []
        for invalid in ([], [-1], [config["vocab_size"]], [57] * (info["limit"] + 1)):
            try:
                request(engine, invalid, 1)
            except ValueError:
                continue
            raise AssertionError("Invalid prompt accepted")
        for text, chat in prompts:
            ids = encode(text, chat)
            # A partially filled assistant turn exercises an actual model EOS.
            if model == "smollm2" and text == "What is 2+2?":
                ids += encode("4.", False)
            result = request(engine, ids, 12, True)
            if text == "What is 2+2?":
                assert result["reason"] == "eos" and result["ids"][-1] in info["eos"]
            predicted = result["ids"]
            assert predicted == request(engine, ids, 12)["ids"]
            assert len(predicted) <= 12
            for step, token in enumerate(predicted):
                assert 0 <= token < config["vocab_size"]
                scores = forward(ids, weights)
                assert torch.isfinite(scores).all()
                best = scores.argmax().item()
                if token != best:
                    margin = (scores[best] - scores[token]).item()
                    raise AssertionError(f"{text} step {step}: GPU {token}, CPU {best}, margin {margin}")
                ids.append(token)
                if token in info["eos"]:
                    assert step == len(predicted) - 1 and result["reason"] == "eos"
            if predicted[-1] not in info["eos"]:
                assert len(predicted) == 12 and result["reason"] == "max_tokens"
            print(text, result["reason"], result["free_mib"], predicted,
                  repr(tokenizer.decode(predicted, skip_special_tokens=True)), flush=True)


if __name__ == "__main__":
    weights = load_weights()
    ids = json.loads(Path("data/input_tokens.json").read_text())["token_ids"]
    if "--generation" in sys.argv:
        verify_generation(weights, "on" if "--cache" in sys.argv else "off",
                          "optimized" if "--optimized" in sys.argv else "baseline")
    elif "--layer" in sys.argv:
        x = weights["model.embed_tokens.weight"][ids]
        compare("layer", layer(x, weights, 0))
    else:
        if model != "smollm2":
            import generate
            generate.select_model(model)
            ids = generate.encode("I love CUDA", False)
            with generate.start_engine(model=model) as engine:
                info = json.loads(engine.stdout.readline())
                print(json.dumps({"ids": ids, "snapshot": True}), file=engine.stdin, flush=True)
                assert json.loads(engine.stdout.readline())["snapshot"]
        forward(ids, weights, True)
