"""Tiny local fixtures exercise architecture branches without downloading weights."""
import json
import subprocess
import tempfile
from pathlib import Path

import torch
import verify_model as ref


def fixture(path, qwen):
    config = dict(ref.config)
    architecture = "Qwen2ForCausalLM" if qwen else "LlamaForCausalLM"
    config.update(rope_scaling=None, architectures=[architecture], model_type="qwen2" if qwen else "llama",
                  hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
                  attention_bias=qwen, tie_word_embeddings=qwen, eos_token_id=[2, 3])
    (path / "models").mkdir(exist_ok=True)
    (path / "build").mkdir(exist_ok=True)
    entry = {"architecture": architecture, "directory": "."}
    (path / "models/registry.json").write_text(json.dumps({"fixture": entry}))
    for name in ("config", "generation_config"):
        (path / (name + ".json")).write_text(json.dumps(config))
    torch.manual_seed(42)
    header = {}
    data = bytearray()

    def add(name, *shape):
        tensor = (torch.randn(*shape) * 0.2).bfloat16()
        start = len(data)
        data.extend(bytes(tensor.untyped_storage()))
        header[name] = dict(shape=shape, dtype="BF16", data_offsets=[start, len(data)])

    add("model.embed_tokens.weight", 64, 32)
    add("model.norm.weight", 32)
    if not qwen:
        add("lm_head.weight", 64, 32)
    for i in range(2):
        prefix = f"model.layers.{i}."
        add(prefix + "input_layernorm.weight", 32)
        add(prefix + "post_attention_layernorm.weight", 32)
        for name, size in [("q", 32), ("k", 16), ("v", 16), ("o", 32)]:
            key = prefix + "self_attn." + name + "_proj."
            add(key + "weight", size, 32)
            if qwen and name != "o":
                add(key + "bias", size)
        for name in ("gate", "up"):
            add(prefix + "mlp." + name + "_proj.weight", 48, 32)
        add(prefix + "mlp.down_proj.weight", 32, 48)
    encoded = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(len(encoded).to_bytes(8, "little") + encoded + data)
    return config


def check(path, qwen):
    ref.config = fixture(path, qwen)
    ref.root = path
    ref.heads, ref.kv_heads, ref.dim = 4, 2, 8
    weights = ref.load_weights()
    command = [str(Path("build/Release/AdaptiveCUDA.exe").resolve()), "--generate",
               "--model", "fixture", "--cache", "on", "--kernels", "optimized"]
    ids = [1, 7, 12]
    messages = [{"snapshot": True, "ids": ids},
                {"ids": ids, "max_new_tokens": 4, "fixed": True}, {"unload": True}]
    result = subprocess.run(command, cwd=path, input="".join(json.dumps(m) + "\n" for m in messages),
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    info, snapshot, output, cleanup = map(json.loads, result.stdout.splitlines())
    assert info["eos"] == [2, 3] and snapshot["snapshot"]
    raw = bytearray((path / "build/logits.bin").read_bytes())
    actual = torch.frombuffer(raw, dtype=torch.float32)
    torch.testing.assert_close(actual, ref.forward(ids, weights), atol=1e-4, rtol=1e-4)
    assert len(output["ids"]) == 4
    for token in output["ids"]:
        assert token == ref.forward(ids, weights).argmax().item()
        ids.append(token)
    print(ref.config["model_type"], "synthetic logits and decode PASS", cleanup)
    ref.config["rope_scaling"] = {"rope_type": "llama3"}
    (path / "config.json").write_text(json.dumps(ref.config))
    rejected = subprocess.run(command, cwd=path, text=True, capture_output=True, input="")
    assert rejected.returncode and "Scaled RoPE" in rejected.stderr


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="build") as directory:
        check(Path(directory), False)
        check(Path(directory), True)
