""" Unit tests for Part 2: Safetensors reader/writer, weight mapping, and direct loading."""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from llamojo import (
    SafetensorsFile,
    save_safetensors,
    load_safetensors_dir,
    convert_safetensors_to_gguf,
    hf_to_gguf_name,
    gguf_to_hf_name,
    permute_rope_hf_to_ggml,
    permute_rope_ggml_to_hf,
    Llama,
    LlamojoForCausalLM,
)


class TestSafetensorsAndWeightMaps(unittest.TestCase):
    """ Test suite for Safetensors I/O, Hugging Face weight mapping, and direct loading."""
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_safetensors_io_and_bounds_validation(self):
        tensors = {
            "weight_f32": np.arange(12, dtype=np.float32).reshape(3, 4),
            "weight_i32": np.array([10, 20, 30], dtype=np.int32),
        }
        file_path = os.path.join(self.test_dir, "test.safetensors")
        save_safetensors(tensors, file_path, metadata={"format": "test"})

        sf = SafetensorsFile(file_path)
        self.assertEqual(sorted(sf.tensor_names()), ["weight_f32", "weight_i32"])
        self.assertEqual(sf.metadata.get("format"), "test")

        t_f32 = sf.get_tensor("weight_f32")
        self.assertTrue(np.allclose(t_f32, tensors["weight_f32"]))
        t_i32 = sf.get_tensor("weight_i32")
        self.assertTrue(np.array_equal(t_i32, tensors["weight_i32"]))
        sf.close()

        # Corrupt file test: too small
        bad_path = os.path.join(self.test_dir, "bad.safetensors")
        with open(bad_path, "wb") as f:
            f.write(b"123")
        with self.assertRaises(ValueError):
            _ = SafetensorsFile(bad_path)

    def test_sharded_and_directory_loading(self):
        t1 = {"model.embed_tokens.weight": np.ones((4, 4), dtype=np.float32)}
        t2 = {"model.norm.weight": np.ones((4,), dtype=np.float32) * 2.0}

        f1 = os.path.join(self.test_dir, "shard1.safetensors")
        f2 = os.path.join(self.test_dir, "shard2.safetensors")
        save_safetensors(t1, f1)
        save_safetensors(t2, f2)

        idx = {
            "weight_map": {
                "model.embed_tokens.weight": "shard1.safetensors",
                "model.norm.weight": "shard2.safetensors",
            }
        }
        with open(os.path.join(self.test_dir, "model.safetensors.index.json"), "w") as f:
            json.dump(idx, f)

        loaded = load_safetensors_dir(self.test_dir)
        self.assertIn("model.embed_tokens.weight", loaded)
        self.assertIn("model.norm.weight", loaded)
        self.assertEqual(loaded["model.norm.weight"][0], 2.0)

    def test_weight_naming_taxonomy_and_rope(self):
        # Bijective mapping checks
        self.assertEqual(hf_to_gguf_name("model.embed_tokens.weight"), "token_embd.weight")
        self.assertEqual(hf_to_gguf_name("model.layers.3.self_attn.q_proj.weight"), "blk.3.attn_q.weight")
        self.assertEqual(hf_to_gguf_name("model.layers.3.mlp.down_proj.weight"), "blk.3.attn_down.weight" if False else "blk.3.ffn_down.weight")
        self.assertEqual(gguf_to_hf_name("blk.3.ffn_down.weight"), "model.layers.3.mlp.down_proj.weight")

        # RoPE rotation bijection
        q_orig = np.random.randn(8, 16).astype(np.float32)
        q_ggml = permute_rope_hf_to_ggml(q_orig, n_heads=2, head_dim=4)
        q_hf = permute_rope_ggml_to_hf(q_ggml, n_heads=2, head_dim=4)
        self.assertTrue(np.allclose(q_orig, q_hf))

    def test_direct_safetensors_model_loading_and_inference(self):
        # Construct synthetic HF-format model directory
        model_dir = os.path.join(self.test_dir, "hf_synthetic")
        os.makedirs(model_dir, exist_ok=True)

        cfg = {
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "vocab_size": 8,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(cfg, f)

        weights = {
            "model.embed_tokens.weight": np.random.randn(8, 16).astype(np.float32),
            "model.norm.weight": np.ones((16,), dtype=np.float32),
            "lm_head.weight": np.random.randn(8, 16).astype(np.float32),
            "model.layers.0.input_layernorm.weight": np.ones((16,), dtype=np.float32),
            "model.layers.0.post_attention_layernorm.weight": np.ones((16,), dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": np.random.randn(16, 16).astype(np.float32),
            "model.layers.0.self_attn.k_proj.weight": np.random.randn(8, 16).astype(np.float32),
            "model.layers.0.self_attn.v_proj.weight": np.random.randn(8, 16).astype(np.float32),
            "model.layers.0.self_attn.o_proj.weight": np.random.randn(16, 16).astype(np.float32),
            "model.layers.0.mlp.gate_proj.weight": np.random.randn(32, 16).astype(np.float32),
            "model.layers.0.mlp.up_proj.weight": np.random.randn(32, 16).astype(np.float32),
            "model.layers.0.mlp.down_proj.weight": np.random.randn(16, 32).astype(np.float32),
        }
        save_safetensors(weights, os.path.join(model_dir, "model.safetensors"))

        # 1. Load directly via Llama.from_safetensors
        llm = Llama.from_safetensors(model_dir, n_ctx=32)
        self.assertEqual(int(llm.n_vocab()), 8)
        self.assertEqual(int(llm.n_embd()), 16)
        llm.eval([1, 2], all_logits=True)
        logits = llm.logits_all()
        self.assertEqual(logits.shape, (2, 8))
        llm.close()

        # 2. Load directly via HuggingFace-compat facade LlamojoForCausalLM
        hf_model = LlamojoForCausalLM.from_pretrained(model_dir, n_ctx=32)
        out = hf_model([[1, 2]], output_all_logits=True)
        self.assertEqual(out.logits.shape, (1, 2, 8))
        hf_model.close()

    def test_smollm2_tied_embeddings_and_tokenizer_metadata(self):
        import gguf as gguf_py

        model_dir = os.path.join(self.test_dir, "smollm2_synthetic")
        os.makedirs(model_dir, exist_ok=True)

        cfg = {
            "_name_or_path": "HuggingFaceTB/SmolLM2-360M",
            "model_type": "llama",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "vocab_size": 16,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0,
            "tie_word_embeddings": True,
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(cfg, f)

        tok_json = {
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|endoftext|>": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "a": 3,
                    "b": 4,
                    "ab": 5,
                    "1": 6,
                    "2": 7,
                    "Ġ": 8,
                    "c": 9,
                    "d": 10,
                    "e": 11,
                    "f": 12,
                    "g": 13,
                },
                "merges": ["a b", ["c", "d"]],
            },
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": True},
                {"id": 1, "content": "<|im_start|>", "special": True},
                {"id": 2, "content": "<|im_end|>", "special": True},
                {"id": 14, "content": "<think>", "special": True},
                {"id": 15, "content": "</think>", "special": True},
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Digits", "individual_digits": True},
                    {"type": "ByteLevel", "add_prefix_space": False},
                ],
            },
            "decoder": {"type": "ByteLevel"},
        }
        with open(os.path.join(model_dir, "tokenizer.json"), "w") as f:
            json.dump(tok_json, f)

        tok_cfg = {
            "tokenizer_class": "GPT2TokenizerFast",
            "add_bos_token": False,
            "add_prefix_space": False,
            "bos_token": "<|im_start|>",
            "eos_token": "<|im_end|>",
            "unk_token": "<|endoftext|>",
            "pad_token": "<|im_end|>",
            "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        }
        with open(os.path.join(model_dir, "tokenizer_config.json"), "w") as f:
            json.dump(tok_cfg, f)

        q_orig = np.random.randn(32, 32).astype(np.float32)
        weights = {
            "model.embed_tokens.weight": np.random.randn(16, 32).astype(np.float32),
            "model.norm.weight": np.ones((32,), dtype=np.float32),
            "model.layers.0.input_layernorm.weight": np.ones((32,), dtype=np.float32),
            "model.layers.0.post_attention_layernorm.weight": np.ones((32,), dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": q_orig,
            "model.layers.0.self_attn.k_proj.weight": np.random.randn(16, 32).astype(np.float32),
            "model.layers.0.self_attn.v_proj.weight": np.random.randn(16, 32).astype(np.float32),
            "model.layers.0.self_attn.o_proj.weight": np.random.randn(32, 32).astype(np.float32),
            "model.layers.0.mlp.gate_proj.weight": np.random.randn(64, 32).astype(np.float32),
            "model.layers.0.mlp.up_proj.weight": np.random.randn(64, 32).astype(np.float32),
            "model.layers.0.mlp.down_proj.weight": np.random.randn(32, 64).astype(np.float32),
        }
        save_safetensors(weights, os.path.join(model_dir, "model.safetensors"))

        gguf_path = os.path.join(self.test_dir, "smollm2_tied.gguf")
        convert_safetensors_to_gguf(model_dir, gguf_path, arch="llama")

        reader = gguf_py.GGUFReader(gguf_path)
        tensor_names = {t.name for t in reader.tensors}
        self.assertNotIn("output.weight", tensor_names)
        self.assertIn("token_embd.weight", tensor_names)

        def get_str(key):
            return bytes(reader.fields[key].parts[-1]).decode("utf-8")

        def get_scalar(key):
            return reader.fields[key].parts[-1][0]

        self.assertEqual(get_str("tokenizer.ggml.model"), "gpt2")
        self.assertEqual(get_str("tokenizer.ggml.pre"), "smollm")
        self.assertEqual(bool(get_scalar("tokenizer.ggml.add_bos_token")), False)
        self.assertEqual(bool(get_scalar("tokenizer.ggml.add_space_prefix")), False)
        self.assertEqual(int(get_scalar("tokenizer.ggml.bos_token_id")), 1)
        self.assertEqual(int(get_scalar("tokenizer.ggml.eos_token_id")), 2)
        self.assertEqual(int(get_scalar("llama.vocab_size")), 16)
        self.assertEqual(int(get_scalar("llama.rope.dimension_count")), 8)
        self.assertIn("tokenizer.ggml.merges", reader.fields)
        self.assertIn("tokenizer.ggml.token_type", reader.fields)
        self.assertIn("tokenizer.chat_template", reader.fields)

        # Verify rope_layout="neox" keeps attn_q.weight unpermuted
        neox_path = os.path.join(self.test_dir, "smollm2_neox.gguf")
        convert_safetensors_to_gguf(model_dir, neox_path, arch="llama", rope_layout="neox")
        neox_reader = gguf_py.GGUFReader(neox_path)
        q_neox = [t for t in neox_reader.tensors if t.name == "blk.0.attn_q.weight"][0]
        self.assertTrue(np.allclose(np.array(q_neox.data).reshape(32, 32), q_orig))

        # Verify llamojo.Llama loads the tied-embedding GGUF and runs inference
        llm = Llama(model_path=gguf_path, n_ctx=32)
        self.assertEqual(int(llm.n_vocab()), 16)
        llm.eval([1, 5], all_logits=True)
        logits = llm.logits_all()
        self.assertEqual(logits.shape, (2, 16))
        ggml_logits = np.array(logits, copy=True)
        llm.close()

        # Both RoPE layouts describe the same model, so they must give the same logits. Position 1
        # matters: RoPE is the identity at position 0.
        self.assertEqual(int(get_scalar("llama.rope.type")), 0)
        self.assertEqual(int(neox_reader.fields["llama.rope.type"].parts[-1][0]), 2)
        llm_neox = Llama(model_path=neox_path, n_ctx=32)
        llm_neox.eval([1, 5], all_logits=True)
        np.testing.assert_allclose(np.array(llm_neox.logits_all()), ggml_logits, atol=1e-4)
        llm_neox.close()
        with self.assertRaises(ValueError):
            convert_safetensors_to_gguf(model_dir, neox_path, arch="llama", rope_layout="NeoX")


if __name__ == "__main__":
    unittest.main()

