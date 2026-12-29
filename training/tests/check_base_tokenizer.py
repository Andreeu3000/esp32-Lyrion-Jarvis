#!/usr/bin/env python3
"""Check the Python tokenizer against the exact C++ runtime using Lyrion-X."""
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lyrion_jarvis import ByteBPE

MODEL = Path("models/base/lyrion_x_q4.bin")
raw = MODEL.read_bytes()
h = struct.unpack("<12I2f2I", raw[:64])
vocab = h[2]
off = 64
entries = []
for _ in range(vocab):
    score, typ, size = struct.unpack_from("<fBB", raw, off)
    off += 6
    token = raw[off:off+size].decode("utf-8", errors="replace")
    off += size
    entries.append({"text": token, "score": score, "type": typ})

tok = ByteBPE(entries)
samples = [
    "Tú: hola, ¿cómo estás?",
    "Lyrion: ¡bien! acción, pingüino.",
    "mañana hay café y programación",
    'Sistema: {"type":"tool_call","tool":"gpio.write","args":{"pin":4,"value":1}}',
    "Tú: enciende el pin 7\nLyrion:"
]
for sample in samples:
    expected = tok.encode(sample)
    actual_text = subprocess.check_output(
        ["/tmp/tokenizer-parity", str(MODEL), sample], text=True
    ).strip()
    actual = [int(x) for x in actual_text.split(",")] if actual_text else []
    if actual != expected:
        raise SystemExit(f"Tokenizer mismatch for {sample!r}: py={expected} cpp={actual}")
print(f"Python/C++ Lyrion-X tokenizer parity: OK ({len(samples)} cases)")
