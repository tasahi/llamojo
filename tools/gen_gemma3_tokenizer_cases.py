"""Write Gemma 3 tokenizer reference cases from the Hugging Face tokenizer.

Usage:
    python tools/gen_gemma3_tokenizer_cases.py TOKENIZER_JSON OUT_TSV [EXTRA_TEXT_FILE ...]

TOKENIZER_JSON is the `tokenizer.json` of google/gemma-3-270m-it (any Gemma 3 size has the same
tokenizer). Needs the `tokenizers` package. Each output line is

    parse_special <TAB> add_special <TAB> hex(utf-8 text) <TAB> ids <TAB> hex(decoded text)

where the decoded text is the Hugging Face `decode(ids, skip_special_tokens=False)`.
`tests/test_gemma3.mojo` checks llamojo's ids and its detokenizer (special tokens kept) against
every line. Hugging Face always splits its
added tokens out of the text, so a line whose text contains a CONTROL piece such as
`<start_of_turn>` is only checked with parse_special = 1; plain text is checked in both modes.
Each non-empty line of an EXTRA_TEXT_FILE becomes one more case.
"""

import re
import sys

from tokenizers import Tokenizer


def countdown_prompt(nums, target, lang):
    n = "[" + ", ".join(str(x) for x in nums) + "]"
    if lang == "es":
        return (
            f"Usando los números {n}, crea una ecuación que sea igual a {target}"
            ". Puedes usar las operaciones aritméticas básicas (+, -, *, /) y cada número solo se puede usar"
            " una vez. Muestra tu razonamiento entre las etiquetas <think> </think>. Y devuelve la respuesta"
            " final entre las etiquetas <answer> </answer>, por ejemplo <answer> (1 + 2) / 3 </answer>."
        )
    return (
        f"Using the numbers {n}, create an equation that equals {target}"
        ". You can use basic arithmetic operations (+, -, *, /) and each number can only be used once."
        " Show your work in <think> </think> tags. And return the final answer in <answer> </answer>"
        " tags, for example <answer> (1 + 2) / 3 </answer>."
    )


def chat(user, reply=None):
    s = f"<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n"
    if reply is not None:
        s += reply + "<end_of_turn>\n"
    return s


def base_cases():
    texts = [
        "Hello world",
        " Hello world",
        "  two leading spaces",
        "trailing space ",
        "a  b   c    d",
        "line one\nline two\n\nline four\n\n\n\nend",
        "\n\nstarts with newlines",
        "tabs\tand\t\tmore\t\t\ttabs",
        "mixed \t \n whitespace",
        "<table><tr><td>cell</td></tr></table>",
        "<h1>Title</h1>\n<p>Para <b>bold</b></p>",
        "El niño comió una piña en el año 2024. ¿Qué pasó? ¡Increíble!",
        "Él está aquí; ella también. Acción, corazón, pingüino, cigüeña.",
        "ÁÉÍÓÚ áéíóú Ññ Üü ¿¡ «comillas» — guion largo…",
        "Français: déjà vu, garçon, œuvre. Deutsch: Größe, Straße, über.",
        "日本語のテキストと中文文本",
        "Emoji: 😀🎉👍🏽 and 🇪🇸",
        "Math: 3 + 4 * (2 - 1) / 5 = 3.8, 10^6, x² ≤ y³",
        "(25 + 3) * 2 = 56",
        "<think> 63 - 41 = 22, 22 * 3 = 66 </think>\n<answer> (63 - 41) * 3 </answer>",
        "def f(x):\n    return x * 2  # comment\n",
        "    indented with four spaces",
        "URL https://example.com/path?q=1&r=2#frag",
        "rare bytes \x01\x7f and \u200b zero width",
        "ſtrange ﬁ ligature ｆｕｌｌ width",
        "a",
        " ",
        "\n",
        "x" * 300,
    ]
    for nums, target in [([44, 19, 35], 98), ([3, 85, 22], 66), ([7, 64, 2, 90], 21)]:
        for lang in ("en", "es"):
            texts.append(countdown_prompt(nums, target, lang))
    cases = [(0, 0, t) for t in texts] + [(1, 0, t) for t in texts]
    cases.append((0, 1, "Hello world"))
    specials = [
        chat(countdown_prompt([44, 19, 35], 98, "es")),
        chat(countdown_prompt([3, 85, 22], 66, "en"),
             "<think> 85 - 22 = 63, 63 + 3 = 66 </think>\n<answer> 85 - 22 + 3 </answer>"),
        "<bos><start_of_turn>user\nHola<end_of_turn>\n",
        "text<unused0>more<mask>end<eos>",
    ]
    cases += [(1, 0, t) for t in specials]
    cases.append((1, 1, chat("¿Cuánto es 2 + 2?")))
    return cases


def main():
    tok = Tokenizer.from_file(sys.argv[1])
    out = sys.argv[2]
    cases = base_cases()
    for path in sys.argv[3:]:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.strip():
                    cases.append((0, 0, line))
                    cases.append((1, 0, line))
    control = re.compile(r"<(start_of_turn|end_of_turn|bos|eos|pad|unk|mask|unused\d+|start_of_image|end_of_image)>")
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for parse_special, add_special, text in cases:
            if parse_special == 0 and control.search(text):
                continue
            ids = tok.encode(text, add_special_tokens=bool(add_special)).ids
            decoded = tok.decode(ids, skip_special_tokens=False)
            f.write(f"{parse_special}\t{add_special}\t{text.encode('utf-8').hex()}\t"
                    + " ".join(str(i) for i in ids) + f"\t{decoded.encode('utf-8').hex()}\n")
            n += 1
    print(f"wrote {n} cases to {out}")


if __name__ == "__main__":
    main()
