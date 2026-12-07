""" Laya typed-decision prompt assembly, ported from `laya.common.build_head` / `build_sequence`.

One question becomes one encoder sequence:

    [CLS] "<type> question: <instructions>" [SEP] [MASK] " opt0" [MASK] " opt1" ... [SEP] state [SEP]

- `<type>` is `choice`, `score` or `noul`; every `[MASK]` is an option marker whose position the
  decision head reads. Occurrences of the mask piece inside any text are replaced by a space.
- Each option is tokenized on its own (leading space included) and capped at 48 tokens. When the
  options leave fewer than 16 of `head_max_len` tokens, each option is cut to
  max(4, (head_max_len - 16) // n_options) tokens. The instruction keeps max(8, remaining) tokens.
- The state fills what is left of `max_len` (minus the closing [SEP]); `truncate_left=True` keeps
  its end (laya does this for conversation lists, newest turn last).

Options are passed already rendered (`laya_render_choice` / `_score` / `_noul` reproduce
`laya.common.render_options`) and the state already serialized (laya uses
`json.dumps(state, ensure_ascii=False)` for dicts and lists, the text itself for strings).

`LayaTokenizer` loads the vocabulary GGUF written by `python/llamojo/convert_laya_vocab.py`.
"""

from std.collections import List
from std.memory.alloc import unsafe_alloc
from .types import llama_token, null_ptr
from .gguf import gguf_load_from_file, GGUFValueType
from .vocab import llama_vocab, llama_vocab_p, tokenize_text

comptime LAYA_QTYPE_CHOICE: Int = 0
comptime LAYA_QTYPE_SCORE: Int = 1
comptime LAYA_QTYPE_NOUL: Int = 2
comptime LAYA_OPTION_MAX_TOKENS: Int = 48


def laya_qtype_id(name: String) raises -> Int:
    """ Convert a Laya question type string (`choice`, `score`, `noul`) to its integer ID."""
    if name == "choice":
        return LAYA_QTYPE_CHOICE
    if name == "score":
        return LAYA_QTYPE_SCORE
    if name == "noul":
        return LAYA_QTYPE_NOUL
    raise Error("laya: unknown question type '" + name + "' (use choice, score or noul)")


def laya_qtype_name(qtype: Int) raises -> String:
    """ Convert a Laya question type integer ID back to its string name."""
    if qtype == LAYA_QTYPE_CHOICE:
        return "choice"
    if qtype == LAYA_QTYPE_SCORE:
        return "score"
    if qtype == LAYA_QTYPE_NOUL:
        return "noul"
    raise Error("laya: unknown question type id " + String(qtype))


def laya_render_choice(keys: List[String], descriptions: List[String]) -> List[String]:
    """ `"key: description"`, or the key alone when its description is empty."""
    var out = List[String]()
    for i in range(len(keys)):
        var desc = descriptions[i] if i < len(descriptions) else String("")
        if desc.byte_length() == 0:
            out.append(keys[i])
        else:
            out.append(keys[i] + ": " + desc)
    return out^


def laya_render_score(levels: List[String]) -> List[String]:
    """ `"level i: description"` for each level, index 0 first."""
    var out = List[String]()
    for i in range(len(levels)):
        out.append("level " + String(i) + ": " + levels[i])
    return out^


def laya_render_noul(
    false_desc: String = "",
    true_desc: String = "",
    false_label: String = "false",
    true_label: String = "true",
) -> List[String]:
    """ [false, true] options with laya's default criteria when a description is empty."""
    var out = List[String]()
    out.append(false_label + ": " + (false_desc if false_desc.byte_length() > 0 else String("no, the statement does not hold")))
    out.append(true_label + ": " + (true_desc if true_desc.byte_length() > 0 else String("yes, the statement holds")))
    return out^


struct LayaSequence(Movable):
    """ Tokenized Laya encoder prompt with `[MASK]` marker positions and truncation stats."""
    var ids: List[llama_token]
    var markers: List[Int]
    var qtype: Int
    var state_tokens: Int        # tokens of the serialized state
    var state_tokens_used: Int   # after clamping to the room left by the question
    var options_distinct: Int    # options that still have a token span of their own

    def __init__(out self):
        """ Initialize an empty Laya sequence container."""
        self.ids = List[llama_token]()
        self.markers = List[Int]()
        self.qtype = 0
        self.state_tokens = 0
        self.state_tokens_used = 0
        self.options_distinct = 0


struct LayaTokenizer(Movable):
    """ mmBERT vocabulary + the Laya checkpoint limits, loaded from a vocabulary GGUF."""
    var vocab: llama_vocab_p
    var max_len: Int
    var head_max_len: Int
    var temperature: List[Float32]
    var cls_id: llama_token
    var sep_id: llama_token
    var mask_id: llama_token
    var mask_piece: String

    def __init__(out self, gguf_path: String) raises:
        """ Load a Laya vocabulary GGUF and extract special token IDs and prompt limits."""
        var ctx = gguf_load_from_file(gguf_path, vocab_only=True)
        var vocab = unsafe_alloc[llama_vocab](1)
        vocab.unsafe_write(llama_vocab(ctx))
        if vocab[].mask_id < 0:
            raise Error("LayaTokenizer: the vocabulary has no mask token")
        self.vocab = vocab
        self.max_len = ctx.get_int("laya.max_len", 512)
        self.head_max_len = ctx.get_int("laya.head_max_len", 192)
        self.temperature = List[Float32]()
        var t_opt = ctx.metadata.find("laya.temperature")
        if t_opt and t_opt.value().vtype == GGUFValueType.ARRAY and len(t_opt.value().float_arr) == 3:
            self.temperature = t_opt.value().float_arr.copy()
        else:
            for _ in range(3):
                self.temperature.append(1.0)
        self.cls_id = vocab[].bos_id
        self.sep_id = vocab[].eos_id
        self.mask_id = vocab[].mask_id
        self.mask_piece = vocab[].tokens[Int(vocab[].mask_id)]
        ctx.free()  # llama_vocab keeps its own copies of the strings

    def __init__(out self, vocab: llama_vocab_p, max_len: Int, head_max_len: Int):
        """ Wrap an already built vocabulary (takes ownership; `free` releases it)."""
        self.vocab = vocab
        self.max_len = max_len
        self.head_max_len = head_max_len
        self.temperature = List[Float32]()
        for _ in range(3):
            self.temperature.append(1.0)
        self.cls_id = vocab[].bos_id
        self.sep_id = vocab[].eos_id
        self.mask_id = vocab[].mask_id
        self.mask_piece = vocab[].tokens[Int(vocab[].mask_id)] if vocab[].mask_id >= 0 else String("<mask>")

    def encode(self, text: String) -> List[llama_token]:
        """ `tok(text, add_special_tokens=False)["input_ids"]`: added tokens are split out of the text."""
        return tokenize_text(self.vocab, text, add_special=False, parse_special=True)

    def free(mut self):
        """ Release the owned `llama_vocab` allocation."""
        if Int(self.vocab) != 0:
            self.vocab.unsafe_deinit_pointee()
            self.vocab.unsafe_free()
            self.vocab = null_ptr[llama_vocab]()


def laya_build_sequence(
    tok: LayaTokenizer,
    qtype_name: String,
    instructions: String,
    options: List[String],
    state: String,
    truncate_left: Bool = False,
    max_len: Int = -1,
    head_max_len: Int = -1,
) raises -> LayaSequence:
    """ Token ids and option-marker positions for one question over one serialized state."""
    var L = max_len if max_len > 0 else tok.max_len
    var H = head_max_len if head_max_len > 0 else tok.head_max_len
    if len(options) == 0:
        raise Error("laya_build_sequence: a question needs at least one option")
    var seq = LayaSequence()
    seq.qtype = laya_qtype_id(qtype_name)
    var mask = tok.mask_piece

    # Question head: "<type> question: <instructions>"
    var head_ids = tok.encode(qtype_name + " question: " + instructions.replace(mask, " "))

    # Options: [MASK] + first 48 tokens of " <option>"
    var opt_ids = List[List[llama_token]]()
    var opt_total = 0
    for i in range(len(options)):
        var o = List[llama_token]()
        o.append(tok.mask_id)
        var toks = tok.encode(" " + options[i].replace(mask, " "))
        for j in range(min(len(toks), LAYA_OPTION_MAX_TOKENS)):
            o.append(toks[j])
        opt_total += len(o)
        opt_ids.append(o^)
    var opt_budget = H - opt_total
    if opt_budget < 16:
        var per = max(4, (H - 16) // max(1, len(opt_ids)))
        opt_total = 0
        for i in range(len(opt_ids)):
            while len(opt_ids[i]) > per:
                _ = opt_ids[i].pop()
            opt_total += len(opt_ids[i])
        opt_budget = H - opt_total
    var head_keep = min(len(head_ids), max(8, opt_budget))

    # Distinct option spans (identical spans cannot be told apart by the head)
    var distinct = 0
    for i in range(len(opt_ids)):
        var dup = False
        for j in range(i):
            if len(opt_ids[i]) == len(opt_ids[j]):
                var same = True
                for k in range(len(opt_ids[i])):
                    if opt_ids[i][k] != opt_ids[j][k]:
                        same = False
                        break
                if same:
                    dup = True
                    break
        if not dup:
            distinct += 1
    seq.options_distinct = distinct

    seq.ids.append(tok.cls_id)
    for i in range(head_keep):
        seq.ids.append(head_ids[i])
    seq.ids.append(tok.sep_id)
    for i in range(len(opt_ids)):
        seq.markers.append(len(seq.ids))
        for k in range(len(opt_ids[i])):
            seq.ids.append(opt_ids[i][k])
    seq.ids.append(tok.sep_id)

    # State fills the remaining room (one slot kept for the closing [SEP]).
    var room = max(0, L - len(seq.ids) - 1)
    var st = tok.encode(state.replace(mask, " "))
    seq.state_tokens = len(st)
    var start = 0
    var end = min(len(st), room)
    if truncate_left:
        start = max(0, len(st) - room)
        end = len(st)
    seq.state_tokens_used = end - start
    for i in range(start, end):
        seq.ids.append(st[i])
    seq.ids.append(tok.sep_id)

    # Clamp to max_len; markers past it are dropped (laya then refuses the question).
    while len(seq.ids) > L:
        _ = seq.ids.pop()
    var kept = List[Int]()
    for i in range(len(seq.markers)):
        if seq.markers[i] < L:
            kept.append(seq.markers[i])
    if len(kept) != len(options):
        raise Error("laya_build_sequence: only " + String(len(kept)) + " of " + String(len(options))
                    + " option markers fit in max_len=" + String(L) + "; lower head_max_len or use fewer options")
    seq.markers = kept^
    return seq^
