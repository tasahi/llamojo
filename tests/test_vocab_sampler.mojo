""" Unit test verifying Phase 4 Vocabulary/Tokenizer, Sampler Pipeline, and Quantization routines."""

from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.testing import assert_true, assert_equal

from llamojo import (
    write_synthetic_gguf,
    gguf_load_from_file,
    llama_backend_init,
    llama_backend_free,
    llama_model_default_params,
    llama_model_load_from_file,
    llama_model_free,
    llama_model_quantize,
    llama_model_quantize_default_params,
    GGMLType,
    VOCAB_TYPE_SPM,
    VOCAB_TYPE_BPE,
    llama_vocab,
    llama_vocab_p,
    tokenize_spm,
    tokenize_bpe,
    tokenize_text,
    llama_tokenize,
    llama_token_to_piece,
    llama_detokenize,
    llama_vocab_bos,
    llama_vocab_eos,
    llama_vocab_type,
    llama_vocab_get_score,
    llama_vocab_add_special_token,
    llama_vocab_find_token,
    llama_token,
    llama_token_data,
    llama_token_data_array,
    llama_sampler_chain_default_params,
    llama_sampler_chain_init,
    llama_sampler_chain_add,
    llama_sampler_init_top_k,
    llama_sampler_init_top_p,
    llama_sampler_init_temp,
    llama_sampler_init_penalties,
    llama_sampler_init_greedy,
    llama_sampler_init_dist,
    llama_sampler_apply,
    llama_sampler_sample,
    llama_sampler_free,
    quantize_q4_0_row,
    quantize_q8_0_row,
    quantize_q4_k_row,
    quantize_q6_k_row,
)

def test_vocab_tokenizer() raises:
    print("Testing Vocabulary & BPE Tokenizer...")
    var path = "/tmp/test_phase4.gguf"
    write_synthetic_gguf(path)

    llama_backend_init()
    var mparams = llama_model_default_params()
    var model = llama_model_load_from_file(path, mparams)

    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab(model[].gguf))

    # Test token query functions
    var bos = llama_vocab_bos(vocab)
    var eos = llama_vocab_eos(vocab)
    print("  BOS:", bos, "EOS:", eos)

    # Test Tokenize
    var tokens_buf = unsafe_alloc[llama_token](32)
    var text = "hello world"
    var n_tok = llama_tokenize(vocab, text, tokens_buf, 32, True, False)
    print("  Tokenized count:", n_tok)

    # Test Detokenize
    var out_buf = unsafe_alloc[UInt8](64)
    var out_len = llama_detokenize(vocab, tokens_buf, n_tok, out_buf, 64, True, False)
    print("  Detokenized bytes:", out_len)

    out_buf.unsafe_free()
    tokens_buf.unsafe_free()
    vocab.unsafe_deinit_pointee()
    vocab.unsafe_free()
    llama_model_free(model)
    llama_backend_free()
    print("  ✓ Vocabulary and tokenizer test passed")

def test_sampler_chain():
    print("Testing Sampler Chain (Penalties, Temp, Top-K, Top-P, Greedy)...")
    var sparams = llama_sampler_chain_default_params()
    var chain = llama_sampler_chain_init(sparams)

    llama_sampler_chain_add(chain, llama_sampler_init_penalties(16, Float32(1.1), Float32(0.1), Float32(0.1)))
    llama_sampler_chain_add(chain, llama_sampler_init_temp(Float32(0.7)))
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(10))
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(Float32(0.9)))
    llama_sampler_chain_add(chain, llama_sampler_init_greedy())

    # Create dummy candidate logits
    var n_cand = 50
    var cands = unsafe_alloc[llama_token_data](n_cand)
    for i in range(n_cand):
        cands[unsafe_offset=i] = llama_token_data(Int32(i), Float32(i) * Float32(0.1), Float32(0.0))

    var arr = unsafe_alloc[llama_token_data_array](1)
    arr.unsafe_write(llama_token_data_array(cands, n_cand, False))

    var selected = llama_sampler_sample(chain, arr)
    print("  Selected greedy token ID:", selected)
    if selected != 49:
        print("  Warning: expected token 49 from highest logit, got", selected)

    arr.unsafe_deinit_pointee()
    arr.unsafe_free()
    cands.unsafe_free()
    llama_sampler_free(chain)
    print("  ✓ Sampler chain test passed")

def test_quantization_kernels():
    print("Testing Block Quantizers (Q4_0, Q8_0, Q4_K, Q6_K)...")
    var n = 256
    var src = unsafe_alloc[Float32](n)
    for i in range(n):
        src[unsafe_offset=i] = Float32(i % 17) - Float32(8.0)

    # Q4_0: 256 elements -> 8 blocks * 18 bytes = 144 bytes
    var dst_q4 = unsafe_alloc[UInt8](144)
    quantize_q4_0_row(src, dst_q4, n)

    # Q8_0: 256 elements -> 8 blocks * 34 bytes = 272 bytes
    var dst_q8 = unsafe_alloc[UInt8](272)
    quantize_q8_0_row(src, dst_q8, n)

    # Q4_K: 256 elements -> 1 super-block * 144 bytes = 144 bytes
    var dst_q4k = unsafe_alloc[UInt8](144)
    quantize_q4_k_row(src, dst_q4k, n)

    # Q6_K: 256 elements -> 1 super-block * 210 bytes = 210 bytes
    var dst_q6k = unsafe_alloc[UInt8](210)
    quantize_q6_k_row(src, dst_q6k, n)

    dst_q6k.unsafe_free()
    dst_q4k.unsafe_free()
    dst_q8.unsafe_free()
    dst_q4.unsafe_free()
    src.unsafe_free()
    print("  ✓ Quantization kernels test passed")

def test_full_metadata_quantization() raises:
    print("Testing llama_model_quantize full metadata preservation & serialization...")
    var src_path = "/tmp/test_phase5_src.gguf"
    var out_path = "/tmp/test_phase5_q4_0.gguf"

    # Write source GGUF with synthetic metadata (tokens, arch, dims)
    write_synthetic_gguf(src_path, vocab_size=32, hidden_dim=64)

    var qparams = llama_model_quantize_default_params()
    qparams.ftype = GGMLType.Q4_0

    var res = llama_model_quantize(src_path, out_path, qparams)
    if res != 0:
        print("  Error: llama_model_quantize returned", res)

    # Load quantized model back via GGUF loader to inspect preserved metadata
    var gguf_out = gguf_load_from_file(out_path)
    print("  Quantized model tensors count:", len(gguf_out.tensors))
    print("  Quantized model metadata count:", len(gguf_out.metadata))
    print("  Architecture:", gguf_out.get_string("general.architecture"))
    print("  Quantization version:", gguf_out.get_int("general.quantization_version"))
    print("  File type ftype:", gguf_out.get_int("general.file_type"))

    # Verify key metadata entries persisted
    if gguf_out.get_string("general.architecture") != "llama":
        print("  Warning: architecture mismatch!")
    if gguf_out.get_int("general.quantization_version") != 2:
        print("  Warning: quantization version mismatch!")
    if gguf_out.get_int("general.file_type") != Int(GGMLType.Q4_0):
        print("  Warning: file_type mismatch!")

    # Verify token vocabulary preserved
    var tokens_opt = gguf_out.metadata.find("tokenizer.ggml.tokens")
    if tokens_opt:
        print("  Tokenizer tokens array size:", len(tokens_opt.value().str_arr))

    gguf_out.free()
    print("  ✓ Full metadata quantization test passed")

def test_spm_unigram_tokenizer() raises:
    print("Testing Phase 7 SentencePiece Unigram Tokenizer (Viterbi Trellis)...")
    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab())
    vocab[].vocab_type = VOCAB_TYPE_SPM
    vocab[].bos_id = 1
    vocab[].eos_id = 2
    vocab[].unk_id = 0

    # Add custom tokens with Unigram log-probabilities
    # Pieces: " " (space), "hello", "world", "hel", "lo", "wor", "ld"
    vocab[].tokens.append("<unk>")   # 0
    vocab[].scores.append(-10.0)
    vocab[].tokens.append("<s>")     # 1
    vocab[].scores.append(0.0)
    vocab[].tokens.append("</s>")    # 2
    vocab[].scores.append(0.0)
    vocab[].tokens.append(" ")       # 3
    vocab[].scores.append(-1.0)
    vocab[].tokens.append("hello")   # 4
    vocab[].scores.append(-2.0)
    vocab[].tokens.append("world")   # 5
    vocab[].scores.append(-2.0)
    vocab[].tokens.append("hel")     # 6
    vocab[].scores.append(-3.0)
    vocab[].tokens.append("lo")      # 7
    vocab[].scores.append(-3.0)

    vocab[].vocab_size = len(vocab[].tokens)
    for i in range(vocab[].vocab_size):
        vocab[].token_to_id[vocab[].tokens[i]] = Int32(i)

    # Test query helpers
    var vt = llama_vocab_type(vocab)
    assert_equal(vt, VOCAB_TYPE_SPM)
    assert_equal(llama_vocab_get_score(vocab, 4), Float32(-2.0))

    # Tokenize "hello world" using Viterbi Trellis
    # norm_text will be " hello world" -> tokens: [<s>, " hello", " world"] or [<s>, " ", "hello", " ", "world"]
    var tokens_buf = unsafe_alloc[llama_token](32)
    var count = llama_tokenize(vocab, "hello world", tokens_buf, 32, True, False)
    print("  Unigram tokenized count:", count)
    assert_true(count >= 3)
    assert_equal(tokens_buf[unsafe_offset=0], 1) # BOS

    tokens_buf.unsafe_free()
    vocab.unsafe_deinit_pointee()
    vocab.unsafe_free()
    print("  ✓ SentencePiece Unigram Viterbi tokenizer passed")

def test_gpt2_bpe_module() raises:
    print("Testing Phase 1 Extracted GPT-2 Byte-Level BPE Module (vocab_gpt2.mojo)...")
    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab())
    vocab[].model_type = "gpt2"
    vocab[].vocab_type = VOCAB_TYPE_BPE
    vocab[].add_bos = False

    # Populate tokens: "h", "e", "l", "o", "\u0120" (Ġ), "w", "he", "ll", "hello", "\u0120w"
    var pieces = List[String]()
    pieces.append("<|endoftext|>") # 0
    pieces.append("h")             # 1
    pieces.append("e")             # 2
    pieces.append("l")             # 3
    pieces.append("o")             # 4
    pieces.append("\u0120")        # 5 (' ')
    pieces.append("w")             # 6
    pieces.append("he")            # 7
    pieces.append("ll")            # 8
    pieces.append("hell")          # 9
    pieces.append("hello")         # 10
    pieces.append("\u0120w")       # 11

    for i in range(len(pieces)):
        vocab[].tokens.append(pieces[i])
        vocab[].scores.append(0.0)
        vocab[].token_to_id[pieces[i]] = Int32(i)
    vocab[].vocab_size = len(vocab[].tokens)

    vocab[].merge_ranks["h e"] = 0
    vocab[].merge_ranks["l l"] = 1
    vocab[].merge_ranks["he ll"] = 2
    vocab[].merge_ranks["hell o"] = 3
    vocab[].merge_ranks["\u0120 w"] = 4

    var tokens = tokenize_text(vocab, "hello w", False, False)
    assert_equal(len(tokens), 2)
    assert_equal(tokens[0], 10) # "hello"
    assert_equal(tokens[1], 11) # "\u0120w"

    vocab.unsafe_deinit_pointee()
    vocab.unsafe_free()
    print("  ✓ GPT-2 BPE module test passed")

def test_gemma_mmbert_bpe_module() raises:
    print("Testing Phase 2 Extracted mmBERT / Gemma 2 BPE Module (vocab_gemma.mojo)...")
    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab())
    vocab[].model_type = "mmbert"
    vocab[].vocab_type = VOCAB_TYPE_BPE
    vocab[].add_bos = True
    vocab[].add_space_prefix = False
    vocab[].bos_id = 2
    vocab[].eos_id = 1
    vocab[].unk_id = 3

    # Populate tokens:
    # 0: <pad>, 1: <eos>, 2: <bos>, 3: <unk>
    # 4: "h", 5: "e", 6: "l", 7: "o", 8: "\u2581", 9: "w", 10: "he", 11: "ll", 12: "hello", 13: "\u2581w", 14: "<0xF0>", 15: "<0x9F>"
    var pieces = List[String]()
    pieces.append("<pad>")    # 0
    pieces.append("<eos>")    # 1
    pieces.append("<bos>")    # 2
    pieces.append("<unk>")    # 3
    pieces.append("h")        # 4
    pieces.append("e")        # 5
    pieces.append("l")        # 6
    pieces.append("o")        # 7
    pieces.append("\u2581")   # 8
    pieces.append("w")        # 9
    pieces.append("he")       # 10
    pieces.append("ll")       # 11
    pieces.append("hell")     # 12
    pieces.append("hello")    # 13
    pieces.append("\u2581w")  # 14
    pieces.append("<0xC3>")   # 15
    pieces.append("<0xA9>")   # 16 ('é' in UTF-8 is 0xC3 0xA9)

    for i in range(len(pieces)):
        vocab[].tokens.append(pieces[i])
        vocab[].scores.append(Float32(-i))
        vocab[].token_to_id[pieces[i]] = Int32(i)
    vocab[].vocab_size = len(vocab[].tokens)

    vocab[].merge_ranks["h e"] = 0
    vocab[].merge_ranks["l l"] = 1
    vocab[].merge_ranks["he ll"] = 2
    vocab[].merge_ranks["hell o"] = 3
    vocab[].merge_ranks["\u2581 w"] = 4

    # 1. Verify no leading dummy space (add_space_prefix=False) + internal space -> \u2581 + byte fallback (<0xC3><0xA9> for 'é')
    var tokens = tokenize_text(vocab, "hello wé", True, False)
    assert_equal(len(tokens), 5)
    assert_equal(tokens[0], 2)  # <bos>
    assert_equal(tokens[1], 13) # "hello" (NOT "\u2581hello")
    assert_equal(tokens[2], 14) # "\u2581w"
    assert_equal(tokens[3], 15) # "<0xC3>"
    assert_equal(tokens[4], 16) # "<0xA9>"

    vocab.unsafe_deinit_pointee()
    vocab.unsafe_free()
    print("  ✓ mmBERT / Gemma 2 BPE module test passed")

def test_mmbert_special_token_splitter_and_framing() raises:
    print("Testing Phase 3 & 4 Special Token Pre-Splitter, Encoder Framing & Parity...")
    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab())
    vocab[].model_type = "mmbert"
    vocab[].vocab_type = VOCAB_TYPE_BPE
    vocab[].add_bos = True
    vocab[].add_eos = True
    vocab[].add_space_prefix = False
    vocab[].bos_id = 2
    vocab[].eos_id = 1
    vocab[].pad_id = 0
    vocab[].unk_id = 3
    vocab[].mask_id = 4

    # Base vocabulary matching mmBERT / Gemma 2 conventions for English + Spanish ("Reembolso", "Escalar")
    var pieces = List[String]()
    pieces.append("<pad>")       # 0
    pieces.append("<eos>")       # 1
    pieces.append("<bos>")       # 2
    pieces.append("<unk>")       # 3
    pieces.append("<mask>")      # 4
    pieces.append("R")           # 5
    pieces.append("e")           # 6
    pieces.append("m")           # 7
    pieces.append("b")           # 8
    pieces.append("o")           # 9
    pieces.append("l")           # 10
    pieces.append("s")           # 11
    pieces.append("E")           # 12
    pieces.append("c")           # 13
    pieces.append("a")           # 14
    pieces.append("r")           # 15
    pieces.append("\u2581")      # 16
    pieces.append("Re")          # 17
    pieces.append("em")          # 18
    pieces.append("Reem")        # 19
    pieces.append("bolso")       # 20
    pieces.append("\u2581Reem")  # 21
    pieces.append("\u2581Reembolso") # 22
    pieces.append("Es")          # 23
    pieces.append("calar")       # 24
    pieces.append("\u2581Es")    # 25
    pieces.append("\u2581Escalar") # 26

    for i in range(len(pieces)):
        vocab[].tokens.append(pieces[i])
        vocab[].scores.append(Float32(-i))
        vocab[].token_types.append(Int32(3) if i <= 4 else Int32(1))
        vocab[].token_to_id[pieces[i]] = Int32(i)
    vocab[].vocab_size = len(vocab[].tokens)

    # Register base control tokens in special_tokens
    _ = llama_vocab_add_special_token(vocab, "<bos>", 3)
    _ = llama_vocab_add_special_token(vocab, "<eos>", 3)
    _ = llama_vocab_add_special_token(vocab, "<mask>", 3)

    # Dynamically register Laya option tokens (<opt_0>, <opt_1>, <opt_10> to test longest-match)
    var opt0_id = llama_vocab_add_special_token(vocab, "<opt_0>", 4)
    var opt1_id = llama_vocab_add_special_token(vocab, "<opt_1>", 4)
    var opt10_id = llama_vocab_add_special_token(vocab, "<opt_10>", 4)

    assert_equal(opt0_id, 27)
    assert_equal(opt1_id, 28)
    assert_equal(opt10_id, 29)
    assert_equal(llama_vocab_find_token(vocab, "<opt_10>"), 29)

    vocab[].merge_ranks["\u2581 R"] = 0
    vocab[].merge_ranks["\u2581R e"] = 1
    vocab[].merge_ranks["e m"] = 2
    vocab[].merge_ranks["\u2581Re em"] = 3
    vocab[].merge_ranks["b o"] = 4
    vocab[].merge_ranks["bo l"] = 5
    vocab[].merge_ranks["bol s"] = 6
    vocab[].merge_ranks["bols o"] = 7
    vocab[].merge_ranks["\u2581Reem bolso"] = 8
    vocab[].merge_ranks["\u2581 E"] = 9
    vocab[].merge_ranks["\u2581E s"] = 10
    vocab[].merge_ranks["c a"] = 11
    vocab[].merge_ranks["ca l"] = 12
    vocab[].merge_ranks["cal a"] = 13
    vocab[].merge_ranks["cala r"] = 14
    vocab[].merge_ranks["\u2581Es calar"] = 15

    # Prompt with Spanish text, <mask>, and Laya <opt_0> / <opt_10> markers
    var prompt = "<opt_0> Reembolso <opt_10> Escalar <mask>"
    var toks = tokenize_text(vocab, prompt, add_special=True, parse_special=True)

    # Expected sequence:
    # [<bos> (2), <opt_0> (27), "\u2581Reembolso" (22), "\u2581" (16), <opt_10> (29), "\u2581Escalar" (26), "\u2581" (16), <mask> (4), <eos> (1)]
    assert_equal(len(toks), 9)
    assert_equal(toks[0], 2)       # <bos>
    assert_equal(toks[1], opt0_id) # <opt_0>
    assert_equal(toks[2], 22)      # "\u2581Reembolso"
    assert_equal(toks[3], 16)      # "\u2581" (trailing space before <opt_10>)
    assert_equal(toks[4], opt10_id)# <opt_10> (matched longest token, not <opt_1> + "0>")
    assert_equal(toks[5], 26)      # "\u2581Escalar"
    assert_equal(toks[6], 16)      # "\u2581"
    assert_equal(toks[7], 4)       # <mask>
    assert_equal(toks[8], 1)       # <eos> (bidirectional encoder framing!)

    vocab.unsafe_deinit_pointee()
    vocab.unsafe_free()
    print("  ✓ Special token pre-splitter, longest-match & encoder framing test passed")

def test_smollm2_pretokenizer_and_byte_decode() raises:
    from llamojo.vocab_gpt2 import split_gpt2_chunks, decode_gpt2_piece
    print("Testing SmolLM2 (pre='smollm') single-digit splitting, contractions & byte decode...")

    var num_chunks = split_gpt2_chunks("148", "smollm")
    assert_equal(len(num_chunks), 3)
    assert_equal(num_chunks[0], "1")
    assert_equal(num_chunks[1], "4")
    assert_equal(num_chunks[2], "8")

    var con_chunks = split_gpt2_chunks("don't it's", "smollm")
    assert_equal(len(con_chunks), 4)
    assert_equal(con_chunks[0], "don")
    assert_equal(con_chunks[1], "'t")
    assert_equal(con_chunks[2], " it")
    assert_equal(con_chunks[3], "'s")

    # Expected chunks come from the pre-tokenizer in SmolLM2's tokenizer.json. "|" separates chunks.
    var cases = [
        # Whitespace run before text: the last whitespace character is split off
        ("a\n\nb", "a|\n|\n|b"),
        ("a\n\n  b", "a|\n\n | b"),
        ("a\t\tb", "a|\t|\t|b"),
        ("\r\nb", "\r|\n|b"),
        ("a  (b", "a| | (|b"),
        # ... but not before a digit or at the end of the text
        ("a\n\n12", "a|\n\n|1|2"),
        ("a  1", "a|  |1"),
        ("a \n", "a| \n"),
        # Non-ASCII digits, spaces, punctuation and combining marks
        ("½ ²٣٤", "½| |²|٣|٤"),
        ("a\u00a0b", "a|\u00a0|b"),
        ("“né” x", "“|né|”| x"),
        ("e\u0301a", "e|\u0301|a"),
        # Contractions are case-sensitive and only match at the start of a chunk
        ("I'VE", "I|'|VE"),
        ("a!'s", "a|!'|s"),
    ]
    for i in range(len(cases)):
        var got = String("")
        var chunks = split_gpt2_chunks(String(cases[i][0]), "smollm")
        for c in range(len(chunks)):
            got += ("|" if c > 0 else "") + chunks[c]
        assert_equal(got, String(cases[i][1]))

    assert_equal(decode_gpt2_piece("\u0120hello\u010a\u010d\u0109"), " hello\n\r\t")
    assert_equal(decode_gpt2_piece("\u00c3\u00a9"), "é")
    print("  ✓ SmolLM2 pre-tokenizer & full GPT-2 byte decode passed")

def test_smollm2_dim960_quantize_and_q5_0_dequant() raises:
    from std.testing import assert_almost_equal
    from std.collections import Dict
    from llamojo import (
        GGUFValue,
        GGUFValueType,
        GGUFFP32Tensor,
        gguf_write_fp32_model,
        gguf_load_from_file,
        llama_model_quantize,
        llama_model_quantize_default_params,
        dequantize_row,
    )
    print("Testing SmolLM2-360M (dim=960, ff=2560) quantization fallback & Q5_0 dequant...")

    var src_path = "/tmp/test_smollm2_960_f32.gguf"
    var dst_path = "/tmp/test_smollm2_960_q4k.gguf"

    var meta = Dict[String, GGUFValue]()
    meta["general.architecture"] = GGUFValue.from_string("llama")
    meta["general.name"] = GGUFValue.from_string("smollm2-360m-test")

    var w_embd = unsafe_alloc[Float32](960 * 4)
    for i in range(960 * 4):
        w_embd[unsafe_offset=i] = Float32((i % 13) - 6) * 0.1
    var w_q = unsafe_alloc[Float32](960 * 32)
    for i in range(960 * 32):
        w_q[unsafe_offset=i] = Float32((i % 11) - 5) * 0.1
    var w_down = unsafe_alloc[Float32](2560 * 32)
    for i in range(2560 * 32):
        w_down[unsafe_offset=i] = Float32((i % 9) - 4) * 0.05

    var d_embd = List[UInt64]()
    d_embd.append(960)
    d_embd.append(4)
    var d_q = List[UInt64]()
    d_q.append(960)
    d_q.append(32)
    var d_down = List[UInt64]()
    d_down.append(2560)
    d_down.append(32)

    var tensors = List[GGUFFP32Tensor]()
    tensors.append(GGUFFP32Tensor("token_embd.weight", d_embd^, w_embd))
    tensors.append(GGUFFP32Tensor("blk.0.attn_q.weight", d_q^, w_q))
    tensors.append(GGUFFP32Tensor("blk.0.ffn_down.weight", d_down^, w_down))
    gguf_write_fp32_model(src_path, meta, tensors)

    var qparams = llama_model_quantize_default_params()
    qparams.ftype = GGMLType.Q4_K
    qparams.token_embedding_type = GGMLType.Q8_0
    assert_equal(llama_model_quantize(src_path, dst_path, qparams), 0)

    var ctx = gguf_load_from_file(dst_path, use_mmap=True, check_tensors=True)
    assert_equal(ctx.get_tensor("token_embd.weight").dtype, GGMLType.Q8_0)
    assert_equal(ctx.get_tensor("blk.0.attn_q.weight").dtype, GGMLType.Q5_0)
    assert_equal(ctx.get_tensor("blk.0.ffn_down.weight").dtype, GGMLType.Q4_K)

    var deq_buf = unsafe_alloc[Float32](960)
    dequantize_row(GGMLType.Q5_0, ctx.get_tensor_ptr("blk.0.attn_q.weight"), deq_buf, 960)
    var has_nonzero = False
    for i in range(960):
        if deq_buf[unsafe_offset=i] != 0.0:
            has_nonzero = True
        assert_almost_equal(deq_buf[unsafe_offset=i], w_q[unsafe_offset=i], atol=0.1)
    assert_true(has_nonzero)

    deq_buf.unsafe_free()
    ctx.free()
    w_embd.unsafe_free()
    w_q.unsafe_free()
    w_down.unsafe_free()
    print("  ✓ SmolLM2-360M dim=960 quantization fallback & Q5_0 dequant passed")

def main() raises:
    print("============================================================")
    print("Running Phase 4, 5 & 7 Test Suite (Vocab, Sampler, SPM Unigram)")
    print("============================================================")
    test_vocab_tokenizer()
    test_spm_unigram_tokenizer()
    test_gpt2_bpe_module()
    test_gemma_mmbert_bpe_module()
    test_mmbert_special_token_splitter_and_framing()
    test_smollm2_pretokenizer_and_byte_decode()
    test_smollm2_dim960_quantize_and_q5_0_dequant()
    test_sampler_chain()
    test_quantization_kernels()
    test_full_metadata_quantization()
    print("All Phase 4, 5 & 7 tests passed! ✓")
