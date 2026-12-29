#!/usr/bin/env python3
"""Smoke-test the unmodified Lyrion-X base model through the copied C++ runtime."""
import subprocess
from pathlib import Path

model = "models/base/lyrion_x_q4.bin"
exe = "/tmp/jarvis-host"
prompt = "Tú: hola, ¿cómo estás?\nLyrion:"
run = subprocess.run([exe, model, prompt, "48", "0.6"], check=True, capture_output=True, text=True)
answer = run.stdout.strip()
print("Lyrion-X base response:", repr(answer))
if len(answer) < 4:
    raise SystemExit("Base model returned an unexpectedly short response; check C++ runtime/tokenizer.")
