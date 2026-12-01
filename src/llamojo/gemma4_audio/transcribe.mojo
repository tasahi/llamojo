""" End-to-End Gemma 4 E2B (`gemma4a`) Audio Transcription Pipeline.

Orchestrates:
1. Audio preprocessing (`frontend.mojo`: 16 kHz WAV/PCM -> 30 s 128-bin HTK Log-Mel chunks)
2. USM Conformer encoding (`conformer.mojo`: Log-Mel -> `[n_pos, proj_dim]` soft audio embeddings)
3. Mixed text + soft-audio prefill (`llama_decode`: `<bos>`, `<boa>`, `batch.embd`, `<eoa>`, prompt)
4. Autoregressive greedy decoding until EOS (`1` / `106` / model EOG)
5. Multi-chunk (>30 s) orchestration with KV cache reset per chunk.
"""

from std.collections import List
from std.memory import Pointer, unsafe_memcpy
from std.memory.alloc import unsafe_alloc

from ..types import null_ptr
from ..llama import (
    llama_model,
    llama_model_p,
    llama_context,
    llama_context_p,
    llama_backend_init,
    llama_model_default_params,
    llama_context_default_params,
    llama_model_load_from_file,
    llama_model_free,
    llama_init_from_model,
    llama_free,
    llama_batch_init,
    llama_batch_free,
    llama_decode,
    llama_get_logits_ith,
    llama_kv_cache_clear,
)
from ..vocab import llama_vocab, llama_vocab_p, tokenize_text
from ..whisper.audio import load_wav_file
from .frontend import (
    Gemma4AudioMel,
    Gemma4AudioFrontendCache,
    gemma4_audio_preprocess,
)
from .mmproj import Gemma4AudioMmproj, gemma4_audio_load_mmproj
from .conformer import (
    Gemma4AudioEmbeddings,
    Gemma4AudioEncoderArena,
    gemma4_audio_encode_with_arena,
)

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]

comptime GEMMA4_AUDIO_TOK_PAD: Int32 = 0
comptime GEMMA4_AUDIO_TOK_EOS: Int32 = 1
comptime GEMMA4_AUDIO_TOK_BOS: Int32 = 2
comptime GEMMA4_AUDIO_TOK_EOT: Int32 = 106
comptime GEMMA4_AUDIO_TOK_BOA: Int32 = 256000
comptime GEMMA4_AUDIO_TOK_AUDIO: Int32 = 258881
comptime GEMMA4_AUDIO_TOK_EOA: Int32 = 258883


# ─── Transcription Params & Runtime Context ──────────────────────────────────

struct Gemma4AudioTranscribeParams(Copyable, Movable):
    """Configuration parameters for Gemma 4 E2B audio transcription."""
    var prompt: String
    var language: String
    var max_new_tokens: Int
    var n_threads: Int
    var greedy: Bool
    var boa_token_id: Int32
    var eoa_token_id: Int32

    def __init__(out self):
        self.prompt = ""
        self.language = ""
        self.max_new_tokens = 256
        self.n_threads = 0
        self.greedy = True
        self.boa_token_id = GEMMA4_AUDIO_TOK_BOA
        self.eoa_token_id = GEMMA4_AUDIO_TOK_EOA


struct Gemma4AudioContext(Movable):
    """Combined Gemma 4 text decoder + `gemma4a` Conformer `mmproj` + DSP frontend context."""
    var model: llama_model_p
    var ctx: llama_context_p
    var vocab: llama_vocab_p
    var mmproj: Gemma4AudioMmproj
    var frontend: Gemma4AudioFrontendCache
    var encoder_arena: Gemma4AudioEncoderArena
    var last_transcript: List[UInt8]

    def __init__(
        out self,
        model: llama_model_p,
        ctx: llama_context_p,
        vocab: llama_vocab_p,
        var mmproj: Gemma4AudioMmproj,
        var frontend: Gemma4AudioFrontendCache,
    ):
        self.model = model
        self.ctx = ctx
        self.vocab = vocab
        self.mmproj = mmproj^
        self.frontend = frontend^
        self.encoder_arena = Gemma4AudioEncoderArena()
        self.last_transcript = List[UInt8]()

    def free(mut self):
        self.encoder_arena.free()
        self.frontend.free()
        self.mmproj.free()
        if Int(self.vocab) != 0:
            self.vocab.unsafe_deinit_pointee()
            self.vocab.unsafe_free()
            self.vocab = null_ptr[llama_vocab]()
        if Int(self.ctx) != 0:
            llama_free(self.ctx)
            self.ctx = null_ptr[llama_context]()
        if Int(self.model) != 0:
            llama_model_free(self.model)
            self.model = null_ptr[llama_model]()


# ─── Prompt & Initialization Helpers ─────────────────────────────────────────

def gemma4_audio_default_prompt(language: String = "") -> String:
    """Return Google DeepMind's recommended Gemma 4 ASR transcription instruction prompt."""
    if language != "":
        return (
            "Transcribe the following speech segment in "
            + language
            + " into "
            + language
            + " text. Only output the transcription, with no newlines."
        )
    return "Transcribe the following speech segment into text. Only output the transcription, with no newlines."


def gemma4_audio_init_from_file(
        model_path: String,
        mmproj_path: String,
        n_ctx: Int = 2048,
        n_threads: Int = 0,
    ) raises -> Gemma4AudioContext:
    """Load a Gemma 4 GGUF decoder + `gemma4a` `mmproj` GGUF and initialize DSP frontend."""
    llama_backend_init()

    var mparams = llama_model_default_params()
    var model = llama_model_load_from_file(model_path, mparams)

    var cparams = llama_context_default_params()
    cparams.n_ctx = UInt32(n_ctx)
    cparams.n_batch = UInt32(max(1024, n_ctx))
    cparams.n_threads = Int32(n_threads)
    var ctx = llama_init_from_model(model, cparams)

    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab(model[].gguf))

    var mm: Gemma4AudioMmproj
    try:
        mm = gemma4_audio_load_mmproj(mmproj_path, use_mmap=True)
    except e:
        vocab.unsafe_deinit_pointee()
        vocab.unsafe_free()
        llama_free(ctx)
        llama_model_free(model)
        raise e^

    var fe = Gemma4AudioFrontendCache()
    return Gemma4AudioContext(model, ctx, vocab, mm^, fe^)


# ─── Encoding & Transcription API ────────────────────────────────────────────

def gemma4_audio_encode_pcm(
        mut gctx: Gemma4AudioContext,
        samples: FloatPtr,
        n_samples: Int,
        mut out_emb: Gemma4AudioEmbeddings,
        n_threads: Int = 0,
    ) raises -> Bool:
    """Preprocess 16 kHz mono PCM samples and encode into soft audio embeddings (`<= 30 s` or concatenated chunks)."""
    var chunks = gemma4_audio_preprocess(samples, n_samples, gctx.frontend, n_threads)
    if len(chunks) == 0:
        return False

    if len(chunks) == 1:
        var ok = gemma4_audio_encode_with_arena(
            gctx.mmproj, chunks[0], gctx.encoder_arena, out_emb, n_threads
        )
        chunks[0].free()
        return ok

    # Multi-chunk concatenation
    var all_parts = List[Gemma4AudioEmbeddings]()
    var total_tokens = 0
    var dim = 0
    for i in range(len(chunks)):
        var part = Gemma4AudioEmbeddings()
        if gemma4_audio_encode_with_arena(
            gctx.mmproj, chunks[i], gctx.encoder_arena, part, n_threads
        ):
            total_tokens += part.n_tokens
            dim = part.dim
            all_parts.append(part^)
        else:
            part.free()
        chunks[i].free()

    if total_tokens == 0 or dim == 0:
        for i in range(len(all_parts)):
            all_parts[i].free()
        return False

    out_emb.resize(total_tokens, dim)
    var off = 0
    for i in range(len(all_parts)):
        var cnt = all_parts[i].n_tokens * dim
        unsafe_memcpy(dest=out_emb.data.unsafe_offset(off), src=all_parts[i].data, count=cnt)
        off += cnt
        all_parts[i].free()

    return True


def _append_tokenized_if_nonempty(
        vocab: llama_vocab_p,
        text: String,
        mut dst: List[Int32],
    ):
    if text == "":
        return
    var toks = tokenize_text(vocab, text, add_special=False, parse_special=True)
    for i in range(len(toks)):
        dst.append(toks[i])


def _is_gemma4_stop_token(gctx: Gemma4AudioContext, tok: Int32) -> Bool:
    if tok == GEMMA4_AUDIO_TOK_EOS or tok == GEMMA4_AUDIO_TOK_EOT:
        return True
    if tok == gctx.vocab[].eos_id or tok == gctx.vocab[].eot_id:
        return True
    if tok == gctx.model[].eos_token_id or tok == gctx.model[].eot_token_id:
        return True
    return False


def gemma4_audio_transcribe_chunk(
        mut gctx: Gemma4AudioContext,
        mel: Gemma4AudioMel,
        params: Gemma4AudioTranscribeParams,
    ) raises -> String:
    """Encode a single `<= 30 s` `Gemma4AudioMel` chunk and decode its transcript via Gemma 4."""
    var emb = Gemma4AudioEmbeddings()
    var ok = gemma4_audio_encode_with_arena(
        gctx.mmproj, mel, gctx.encoder_arena, emb, params.n_threads
    )
    if not ok or emb.n_tokens <= 0:
        emb.free()
        return ""

    var model_dim = gctx.model[].config.hidden_dim
    if emb.dim != model_dim:
        var edim = emb.dim
        emb.free()
        raise Error(
            "Audio embedding dim ("
            + String(edim)
            + ") does not match Gemma 4 hidden_dim ("
            + String(model_dim)
            + ")"
        )

    var vocab_size = max(1, gctx.model[].config.vocab_size)
    var max_ctx = gctx.ctx[].max_ctx

    # Reset KV cache for clean chunk inference
    llama_kv_cache_clear(gctx.ctx)
    gctx.ctx[].n_tokens = 0

    # Build prefix tokens: <bos> + <start_of_turn>user\n + <boa>
    var prefix_toks = List[Int32]()
    var bos = gctx.vocab[].bos_id if gctx.vocab[].bos_id >= 0 and Int(gctx.vocab[].bos_id) < vocab_size else GEMMA4_AUDIO_TOK_BOS
    if Int(bos) < vocab_size:
        prefix_toks.append(bos)
    var start_turn = gctx.vocab[].find_token("<start_of_turn>")
    if start_turn >= 0:
        prefix_toks.append(start_turn)
        _append_tokenized_if_nonempty(gctx.vocab, "user\n", prefix_toks)
    if params.boa_token_id >= 0 and Int(params.boa_token_id) < vocab_size:
        prefix_toks.append(params.boa_token_id)

    # Build suffix tokens: <eoa> + prompt + <end_of_turn>\n<start_of_turn>model\n
    var suffix_toks = List[Int32]()
    if params.eoa_token_id >= 0 and Int(params.eoa_token_id) < vocab_size:
        suffix_toks.append(params.eoa_token_id)

    var prompt_str = params.prompt if params.prompt != "" else gemma4_audio_default_prompt(params.language)
    _append_tokenized_if_nonempty(gctx.vocab, prompt_str, suffix_toks)

    var end_turn = gctx.vocab[].find_token("<end_of_turn>")
    if end_turn >= 0 and start_turn >= 0:
        suffix_toks.append(end_turn)
        _append_tokenized_if_nonempty(gctx.vocab, "\n", suffix_toks)
        suffix_toks.append(start_turn)
        _append_tokenized_if_nonempty(gctx.vocab, "model\n", suffix_toks)

    # Ensure total prefill fits within max_ctx
    var n_pre = len(prefix_toks)
    var n_suf = len(suffix_toks)
    var n_aud = emb.n_tokens
    var avail_aud = max_ctx - n_pre - n_suf - 1
    if avail_aud <= 0:
        emb.free()
        raise Error("Context length too small for Gemma 4 audio prefill (max_ctx=" + String(max_ctx) + ")")
    if n_aud > avail_aud:
        n_aud = avail_aud

    var cur_pos = 0

    # 1. Prefill prefix tokens
    if n_pre > 0:
        var b_pre = llama_batch_init(Int32(n_pre), embd=0, n_seq_max=1)
        for i in range(n_pre):
            b_pre.token[unsafe_offset=i] = prefix_toks[i]
            b_pre.pos[unsafe_offset=i] = Int32(cur_pos + i)
            b_pre.logits[unsafe_offset=i] = 0
        var rc_pre = llama_decode(gctx.ctx, b_pre)
        llama_batch_free(b_pre)
        if rc_pre != 0:
            emb.free()
            raise Error("llama_decode failed on audio prefix batch")
        cur_pos += n_pre

    # 2. Prefill soft audio embeddings via batch.embd
    var b_emb = llama_batch_init(Int32(n_aud), embd=Int32(model_dim), n_seq_max=1)
    unsafe_memcpy(dest=b_emb.embd, src=emb.data, count=n_aud * model_dim)
    for i in range(n_aud):
        b_emb.pos[unsafe_offset=i] = Int32(cur_pos + i)
        b_emb.logits[unsafe_offset=i] = 1 if (n_suf == 0 and i == n_aud - 1) else 0
    var rc_emb = llama_decode(gctx.ctx, b_emb)
    llama_batch_free(b_emb)
    emb.free()
    if rc_emb != 0:
        raise Error("llama_decode failed on soft audio embedding batch")
    cur_pos += n_aud
    var last_logits_idx = n_aud - 1

    # 3. Prefill suffix prompt tokens
    if n_suf > 0:
        var b_suf = llama_batch_init(Int32(n_suf), embd=0, n_seq_max=1)
        for i in range(n_suf):
            b_suf.token[unsafe_offset=i] = suffix_toks[i]
            b_suf.pos[unsafe_offset=i] = Int32(cur_pos + i)
            b_suf.logits[unsafe_offset=i] = 1 if i == n_suf - 1 else 0
        var rc_suf = llama_decode(gctx.ctx, b_suf)
        llama_batch_free(b_suf)
        if rc_suf != 0:
            raise Error("llama_decode failed on audio suffix batch")
        cur_pos += n_suf
        last_logits_idx = n_suf - 1

    # 4. Autoregressive greedy decoding loop
    var out_text = String("")
    var max_steps = params.max_new_tokens
    if cur_pos + max_steps >= max_ctx:
        max_steps = max_ctx - cur_pos - 1

    for _ in range(max_steps):
        var logits = llama_get_logits_ith(gctx.ctx, Int32(last_logits_idx))
        var best_tok: Int32 = 0
        var best_val = logits[unsafe_offset=0]
        for v in range(1, vocab_size):
            var val = logits[unsafe_offset=v]
            if val > best_val:
                best_val = val
                best_tok = Int32(v)

        if _is_gemma4_stop_token(gctx, best_tok):
            break

        out_text += gctx.vocab[].token_to_piece_str(best_tok)

        var b_step = llama_batch_init(1, embd=0, n_seq_max=1)
        b_step.token[unsafe_offset=0] = best_tok
        b_step.pos[unsafe_offset=0] = Int32(cur_pos)
        b_step.logits[unsafe_offset=0] = 1
        var rc_step = llama_decode(gctx.ctx, b_step)
        llama_batch_free(b_step)
        if rc_step != 0:
            break
        cur_pos += 1
        last_logits_idx = 0

    return out_text


def gemma4_audio_transcribe_pcm(
        mut gctx: Gemma4AudioContext,
        samples: FloatPtr,
        n_samples: Int,
        params: Gemma4AudioTranscribeParams = Gemma4AudioTranscribeParams(),
    ) raises -> String:
    """Transcribe 16 kHz mono Float32 PCM audio (splitting >30 s inputs into chunks)."""
    var chunks = gemma4_audio_preprocess(samples, n_samples, gctx.frontend, params.n_threads)
    if len(chunks) == 0:
        return ""

    var full_text = String("")
    for i in range(len(chunks)):
        var seg = gemma4_audio_transcribe_chunk(gctx, chunks[i], params)
        chunks[i].free()
        if seg != "":
            if full_text != "":
                full_text += " "
            full_text += seg

    return full_text


def gemma4_audio_transcribe_wav(
        mut gctx: Gemma4AudioContext,
        wav_path: String,
        params: Gemma4AudioTranscribeParams = Gemma4AudioTranscribeParams(),
    ) raises -> String:
    """Load a 16 kHz RIFF `.wav` file and transcribe it using Gemma 4 E2B."""
    var samples = load_wav_file(wav_path)
    var n = len(samples)
    if n == 0:
        return ""
    var ptr = FloatPtr(unsafe_from_address=Int(samples.unsafe_ptr()))
    return gemma4_audio_transcribe_pcm(gctx, ptr, n, params)
