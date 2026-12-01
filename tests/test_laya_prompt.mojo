""" Metaspace (mmBERT) tokenization and Laya prompt assembly on a synthetic vocabulary.

Checks the Hugging Face `Metaspace(prepend_scheme="always", split=True)` behaviour
(`tokenize_metaspace_bpe`) and `laya_build_sequence` (port of `laya.common.build_sequence`).
"""

from std.memory.alloc import unsafe_alloc
from std.testing import assert_true, assert_equal

from llamojo.vocab import llama_vocab, llama_vocab_p, tokenize_text, VOCAB_TYPE_BPE
from llamojo.laya_prompt import (
    LayaTokenizer,
    laya_build_sequence,
    laya_render_choice,
    laya_render_score,
    laya_render_noul,
)


def _make_vocab() -> llama_vocab_p:
    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab())
    vocab[].model_type = "mmbert"
    vocab[].vocab_type = VOCAB_TYPE_BPE
    vocab[].add_space_prefix = True
    vocab[].metaspace_split = True
    vocab[].pad_id = 0
    vocab[].eos_id = 1
    vocab[].bos_id = 2
    vocab[].unk_id = 3
    vocab[].mask_id = 4
    var pieces = List[String]()
    pieces.append("<pad>")          # 0
    pieces.append("<eos>")          # 1
    pieces.append("<bos>")          # 2
    pieces.append("<unk>")          # 3
    pieces.append("<mask>")         # 4
    pieces.append("▁")         # 5
    pieces.append("h")              # 6
    pieces.append("o")              # 7
    pieces.append("l")              # 8
    pieces.append("a")              # 9
    pieces.append("▁h")        # 10
    pieces.append("▁ho")       # 11
    pieces.append("▁hol")      # 12
    pieces.append("▁hola")     # 13
    pieces.append("▁a")        # 14
    pieces.append("<0xC3>")         # 15
    pieces.append("<0xA9>")         # 16
    pieces.append("▁a▁h") # 17: only reachable by merging across a word boundary
    for i in range(len(pieces)):
        vocab[].tokens.append(pieces[i])
        vocab[].token_to_id[pieces[i]] = Int32(i)
        vocab[].token_types.append(Int32(3) if i <= 4 else Int32(1))
    vocab[].vocab_size = len(pieces)
    for i in range(5):
        vocab[].special_tokens.append(pieces[i])
    vocab[].merge_ranks["▁ h"] = 0
    vocab[].merge_ranks["▁h o"] = 1
    vocab[].merge_ranks["▁ho l"] = 2
    vocab[].merge_ranks["▁hol a"] = 3
    vocab[].merge_ranks["▁ a"] = 4
    vocab[].merge_ranks["▁a ▁h"] = 5
    return vocab


def _eq(got: List[Int32], want: List[Int]) raises:
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_equal(Int(got[i]), want[i])


def test_metaspace_tokenizer() raises:
    print("Testing Metaspace(prepend always, split) BPE...")
    var v = _make_vocab()
    # prefix added once, merges inside the word
    _eq(tokenize_text(v, "hola", False, True), [13])
    _eq(tokenize_text(v, " hola", False, True), [13])
    # two spaces: a lone marker word between the words (HF: '▁a', '▁', '▁hola')
    _eq(tokenize_text(v, "a  hola", False, True), [14, 5, 13])
    # merges never cross a word boundary ("▁a▁h" exists but is not produced)
    _eq(tokenize_text(v, "a hola", False, True), [14, 13])
    # byte fallback for an unknown character
    _eq(tokenize_text(v, "é", False, True), [5, 15, 16])
    # added tokens split the text; every span gets its own prefix
    _eq(tokenize_text(v, "hola<mask>hola", False, True), [13, 4, 13])
    # encoder framing when special tokens are requested
    v[].add_bos = True
    v[].add_eos = True
    _eq(tokenize_text(v, "hola", True, True), [2, 13, 1])
    v.unsafe_deinit_pointee()
    v.unsafe_free()
    print("  ✓ Metaspace tokenizer")


def test_laya_sequence() raises:
    print("Testing laya_build_sequence...")
    var tok = LayaTokenizer(_make_vocab(), 64, 32)
    var keys = List[String]()
    keys.append("hola")
    keys.append("a")
    var descs = List[String]()
    descs.append("")
    descs.append("")
    var opts = laya_render_choice(keys, descs)
    assert_equal(opts[0], "hola")
    var seq = laya_build_sequence(tok, "choice", "hola", opts, "hola a hola")
    assert_equal(seq.qtype, 0)
    assert_equal(Int(seq.ids[0]), 2)                 # [CLS]
    assert_equal(len(seq.markers), 2)
    assert_equal(Int(seq.ids[seq.markers[0]]), 4)   # [MASK] marker
    assert_equal(Int(seq.ids[seq.markers[0] + 1]), 13)  # " hola"
    assert_equal(Int(seq.ids[seq.markers[1]]), 4)
    assert_equal(Int(seq.ids[seq.markers[1] + 1]), 14)  # " a"
    assert_equal(Int(seq.ids[seq.markers[0] - 1]), 1)   # [SEP] closes the instruction
    var n = len(seq.ids)
    _eq([seq.ids[n - 5], seq.ids[n - 4], seq.ids[n - 3], seq.ids[n - 2], seq.ids[n - 1]], [1, 13, 14, 13, 1])
    assert_equal(seq.state_tokens, 3)
    assert_equal(seq.state_tokens_used, 3)
    assert_equal(seq.options_distinct, 2)

    # The state is clamped to the room left; truncate_left keeps its end.
    var head_len = n - 4  # everything before the state
    var short_r = laya_build_sequence(tok, "choice", "hola", opts, "hola a hola", max_len=head_len + 2)
    assert_equal(len(short_r.ids), head_len + 2)
    assert_equal(Int(short_r.ids[head_len]), 13)       # first state token kept
    var short_l = laya_build_sequence(tok, "choice", "hola", opts, "hola a hola", truncate_left=True, max_len=head_len + 2)
    assert_equal(Int(short_l.ids[head_len]), 13)       # last state token kept ("▁hola")
    assert_equal(short_l.state_tokens_used, 1)

    # Rendered score / noul options follow laya.common.render_options
    var lv = List[String]()
    lv.append("x")
    assert_equal(laya_render_score(lv)[0], "level 0: x")
    var nl = laya_render_noul()
    assert_equal(nl[0], "false: no, the statement does not hold")
    assert_equal(nl[1], "true: yes, the statement holds")

    # Markers that do not fit are refused
    var raised = False
    try:
        _ = laya_build_sequence(tok, "noul", "hola", nl, "hola", max_len=6)
    except:
        raised = True
    assert_true(raised)
    tok.free()
    print("  ✓ laya_build_sequence")


def main() raises:
    test_metaspace_tokenizer()
    test_laya_sequence()
    print("All Laya prompt tests passed ✓")
