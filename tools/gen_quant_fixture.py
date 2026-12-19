"""Blocks quantized by ggml's own reference code, for tests/test_quantize.mojo.

    python tools/gen_quant_fixture.py <llama.cpp checkout>

Compiles ggml-quants.c with gcc. Writes tests/fixtures/ggml_quants.bin: an int32 n, n float32 values, then
the same values as Q4_0, Q5_0, Q4_K and Q6_K blocks, one after the other.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ggml = Path(sys.argv[1]) / "ggml"
rng = np.random.default_rng(7)
blocks = [
    rng.normal(0, 0.02, 256),
    rng.standard_t(2, 256) * 0.01,                       # outliers
    np.abs(rng.normal(0, 1, 256)),                       # no negative value
    -np.abs(rng.normal(0, 1, 256)),
    np.zeros(256),
    np.where(np.arange(256) < 64, 0, rng.normal(0, 3, 256)),   # some sub-blocks are zero
    np.full(256, 0.5),
    rng.normal(0, 1e-6, 256),                           # some scales are 0 in F16
    np.exp(rng.normal(0, 3, 256)) * rng.choice([-1, 1], 256),  # wide range
    np.arange(256) % 17 - 8.0,
    rng.normal(0, 0.1, 256 * 20) * np.repeat(rng.uniform(0.2, 1, 160), 32),   # enough to reach every search step
]
x = np.concatenate(blocks).astype(np.float32)
names = ["q4_0", "q5_0", "q4_K", "q6_K"]
main = "#include <stdio.h>\n#include <stdlib.h>\n#include \"ggml-quants.h\"\nint main(int c, char ** v) {\n"
main += f"  int n = {len(x)}; float * x = malloc(4 * n); void * y = malloc(4 * n);\n"
main += "  FILE * f = fopen(v[1], \"rb\"); if (fread(x, 4, n, f) != n) return 1; fclose(f); f = fopen(v[2], \"wb\");\n"
for q, per_block in zip(names, [32, 32, 256, 256]):
    main += f"  quantize_row_{q}_ref(x, y, n); fwrite(y, sizeof(block_{q}), n / {per_block}, f);\n"
main += "  fclose(f); return 0; }\n"
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "main.c").write_text(main)
    x.tofile(d / "x.f32")
    subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-ffunction-sections", "-Wl,--gc-sections",
                    "-Wl,--unresolved-symbols=ignore-all", f"-I{ggml}/include", f"-I{ggml}/src",
                    str(d / "main.c"), str(ggml / "src/ggml-quants.c"), "-lm", "-o", str(d / "gen")], check=True)
    subprocess.run([str(d / "gen"), str(d / "x.f32"), str(d / "y.bin")], check=True)
    y = (d / "y.bin").read_bytes()
assert len(y) == len(x) // 32 * (18 + 22) + len(x) // 256 * (144 + 210)
out = Path(__file__).parent.parent / "tests/fixtures/ggml_quants.bin"
out.write_bytes(np.int32(len(x)).tobytes() + x.tobytes() + y)
print("wrote", out, out.stat().st_size, "bytes")

try:
    import gguf.quants as G
except ImportError:
    sys.exit()
at = 0
for q, size in zip(["Q4_0", "Q5_0", "Q4_K", "Q6_K"], [18 / 32, 22 / 32, 144 / 256, 210 / 256]):
    n = int(len(x) * size)
    back = G.dequantize(np.frombuffer(y[at:at + n], np.uint8), getattr(G.GGMLQuantizationType, q))
    at += n
    print(q, "relative RMS error", float(np.sqrt(((back[:256] - x[:256]) ** 2).sum() / (x[:256] ** 2).sum())))
