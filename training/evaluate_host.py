#!/usr/bin/env python3
"""Smoke-evaluate the exported Q4 model through the actual C++ runtime."""
import argparse
import json
import subprocess

SYSTEM = (
    'Sistema: Devuelve exactamente un objeto JSON compacto en una sola linea. '
    'Formatos: {"type":"final","text":"..."}, '
    '{"type":"tool_call","tool":"gpio.write","args":{"pin":4,"value":1}}, '
    '{"type":"tool_call","tool":"gpio.read","args":{"pin":4}}, '
    '{"type":"tool_call","tool":"system.info","args":{}}, '
    '{"type":"clarify","question":"..."}. '
    'GPIO permitidos: 4,5,6,7. No uses markdown ni texto fuera del JSON. '
    'No inventes resultados.\n'
)

CASES = [
    ("hola", ("final", None, None)),
    ("enciende el pin 4", ("tool_call", "gpio.write", {"pin": 4, "value": 1})),
    ("apaga el pin 7", ("tool_call", "gpio.write", {"pin": 7, "value": 0})),
    ("lee el pin 5", ("tool_call", "gpio.read", {"pin": 5})),
    ("cuánta memoria queda", ("tool_call", "system.info", {})),
    ("enciende el led", ("clarify", None, None)),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.15)
    args = ap.parse_args()

    valid = 0
    correct = 0
    for question, expected in CASES:
        prompt = SYSTEM + "Tú: " + question + "\nLyrion:"
        run = subprocess.run(
            [args.exe, args.model, prompt, str(args.tokens), str(args.temperature)],
            check=True, capture_output=True, text=True
        )
        raw = run.stdout.strip()
        try:
            obj = json.loads(raw)
            valid += 1
            ok = obj.get("type") == expected[0]
            if expected[1] is not None:
                ok = ok and obj.get("tool") == expected[1] and obj.get("args") == expected[2]
            if ok:
                correct += 1
            print(f"{'PASS' if ok else 'MISS'} {question!r}: {raw}")
        except Exception:
            print(f"INVALID {question!r}: {raw!r}")

    print(f"temperature={args.temperature:.2f}")
    print(f"RESULT valid_json={valid}/{len(CASES)} expected_intent={correct}/{len(CASES)}")
    if valid == 0:
        raise SystemExit("The exported model produced no valid JSON responses.")

if __name__ == "__main__":
    main()
