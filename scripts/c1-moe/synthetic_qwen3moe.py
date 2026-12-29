#!/usr/bin/env python3
"""Generate or inspect a deterministic tiny Qwen3-MoE GGUF for C1 MoE tests."""
import argparse
import collections
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gguf-py"))
from gguf import GGUFReader, GGUFWriter  # noqa: E402


def generate(output: pathlib.Path) -> None:
    vocab_path = REPO / "models/ggml-vocab-gpt-2.gguf"
    vocab = GGUFReader(vocab_path)
    writer = GGUFWriter(str(output), "qwen3moe")
    for key, field in vocab.fields.items():
        if key.startswith("tokenizer."):
            writer.add_key_value(
                key,
                field.contents(),
                field.types[0],
                field.types[-1] if field.types[0].name == "ARRAY" else None,
            )

    n_embd, n_ff, n_layer = 512, 256, 3
    n_head, n_head_kv, n_expert, n_used = 8, 2, 4, 2
    n_vocab = len(vocab.fields["tokenizer.ggml.tokens"].contents())
    writer.add_name("c1-synthetic-qwen3moe-mixed-k")
    writer.add_context_length(64)
    writer.add_embedding_length(n_embd)
    writer.add_feed_forward_length(n_ff)
    writer.add_expert_feed_forward_length(n_ff)
    writer.add_block_count(n_layer)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_key_length(n_embd // n_head)
    writer.add_value_length(n_embd // n_head)
    writer.add_layer_norm_rms_eps(1.0e-6)
    writer.add_rope_freq_base(10000.0)
    writer.add_expert_count(n_expert)
    writer.add_expert_used_count(n_used)
    writer.add_file_type(0)

    rng = np.random.default_rng(20261219)

    def weights(name, shape, scale=0.02):
        data = rng.normal(0.0, scale, shape).astype(np.float32)
        if not np.isfinite(data).all():
            raise RuntimeError(f"nonfinite generated tensor: {name}")
        writer.add_tensor(name, data)

    def norm(name, size=n_embd):
        writer.add_tensor(name, np.ones(size, dtype=np.float32))

    weights("token_embd.weight", (n_vocab, n_embd))
    norm("output_norm.weight")
    for layer in range(n_layer):
        prefix = f"blk.{layer}"
        norm(prefix + ".attn_norm.weight")
        weights(prefix + ".attn_q.weight", (n_embd, n_embd))
        weights(prefix + ".attn_k.weight", (n_embd // n_head * n_head_kv, n_embd))
        weights(prefix + ".attn_v.weight", (n_embd // n_head * n_head_kv, n_embd))
        weights(prefix + ".attn_output.weight", (n_embd, n_embd))
        norm(prefix + ".attn_q_norm.weight", n_embd // n_head)
        norm(prefix + ".attn_k_norm.weight", n_embd // n_head)
        norm(prefix + ".ffn_norm.weight")
        weights(prefix + ".ffn_gate_inp.weight", (n_expert, n_embd), 0.05)
        weights(prefix + ".ffn_gate_exps.weight", (n_expert, n_ff, n_embd))
        weights(prefix + ".ffn_down_exps.weight", (n_expert, n_embd, n_ff))
        weights(prefix + ".ffn_up_exps.weight", (n_expert, n_ff, n_embd))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"C1_FIXTURE_GENERATED: path={output} tensors={sum(len(x) for x in writer.tensors)} vocab={n_vocab}")


def inspect(path: pathlib.Path) -> None:
    reader = GGUFReader(path)
    counts = collections.Counter(t.tensor_type.name for t in reader.tensors)
    print("C1_FIXTURE_TYPES: " + " ".join(f"{key}={counts[key]}" for key in sorted(counts)))
    for layer, expected in enumerate(("Q4_K", "Q5_K", "Q6_K")):
        names = [f"blk.{layer}.ffn_{part}_exps.weight" for part in ("gate", "down", "up")]
        found = {t.name: t.tensor_type.name for t in reader.tensors if t.name in names}
        print(f"C1_FIXTURE_LAYER: layer={layer} expected={expected} types=" + ",".join(found[n] for n in names))
        if set(found) != set(names) or any(found[n] != expected for n in names):
            raise SystemExit(f"wrong mixed-K fixture types on layer {layer}: {found}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "inspect"))
    parser.add_argument("path", type=pathlib.Path)
    args = parser.parse_args()
    if args.mode == "generate":
        generate(args.path)
    else:
        inspect(args.path)


if __name__ == "__main__":
    main()
