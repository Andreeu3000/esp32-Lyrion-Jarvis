#!/usr/bin/env python3
"""Build reviewed seed examples for Lyrion-X Jarvis JSON SFT."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets/sft/tools.jsonl"
SYSTEM = (
    'Sistema: Devuelve exactamente un objeto JSON compacto en una sola linea. '
    'Formatos: {"type":"final","text":"..."}, '
    '{"type":"tool_call","tool":"gpio.write","args":{"pin":4,"value":1}}, '
    '{"type":"tool_call","tool":"gpio.read","args":{"pin":4}}, '
    '{"type":"tool_call","tool":"system.info","args":{}}, '
    '{"type":"clarify","question":"..."}. '
    'GPIO permitidos: 4,5,6,7. No uses markdown ni texto fuera del JSON. '
    'No inventes resultados.\\n'
)
rows = []

def add(question, obj):
    rows.append({
        "prompt": SYSTEM + "Tú: " + question + "\nLyrion:",
        "completion": json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    })

# Conversación breve: variedad de preguntas y respuestas, no una sola plantilla.
chat = [
    ("hola", "¡Hola! ¿Qué necesitas hacer hoy?"),
    ("buenos días", "¡Buenos días! Estoy listo para ayudarte."),
    ("buenas noches", "¡Buenas noches! ¿En qué te puedo ayudar?"),
    ("qué tal", "Todo listo por aquí. ¿Qué hacemos?"),
    ("cómo estás", "Estoy funcionando y listo para ayudarte."),
    ("gracias", "¡De nada!"),
    ("muchas gracias", "Con gusto. Seguimos cuando quieras."),
    ("quién eres", "Soy Lyrion-Jarvis, un asistente local que funciona en este dispositivo."),
    ("qué puedes hacer", "Puedo conversar y controlar algunos GPIO permitidos cuando me lo pides claramente."),
    ("qué es una computadora", "Una computadora procesa datos siguiendo instrucciones de un programa."),
    ("qué es un microcontrolador", "Es un circuito programable que controla entradas y salidas, como sensores y actuadores."),
    ("qué es un GPIO", "Es un pin configurable como entrada o salida digital."),
    ("qué es un sensor", "Es un componente que mide una condición, como temperatura, luz o movimiento."),
    ("qué es un actuador", "Es un componente que realiza una acción física, como un motor o un relé."),
    ("explícame qué es la memoria RAM", "La RAM guarda temporalmente los datos que un programa necesita mientras se ejecuta."),
    ("qué significa estar offline", "Significa que puedo funcionar sin conectarme a internet."),
    ("puedes buscar en internet", "No tengo acceso a internet desde este modo. Solo puedo usar las funciones locales disponibles."),
    ("puedes mover un servo", "Todavía no tengo una herramienta de servo habilitada, así que no voy a fingir que puedo moverlo."),
    ("puedes controlar un motor", "El control de motores no está habilitado en este firmware."),
    ("cuéntame un chiste", "¿Por qué el microcontrolador llegó tarde? Porque se quedó esperando una interrupción."),
    ("dime algo interesante", "Un microcontrolador puede leer sensores y controlar dispositivos con un programa muy pequeño."),
    ("qué hora es", "No tengo un reloj de tiempo real configurado para consultar la hora actual."),
    ("qué puedes controlar", "En esta versión puedo leer y escribir los GPIO 4, 5, 6 y 7."),
    ("estás conectado a la nube", "No. La inferencia se ejecuta localmente en el ESP32."),
    ("entiendes español", "Sí, puedo procesar instrucciones breves en español."),
    ("responde en español", "Claro. Mantendré las respuestas en español."),
    ("me escuchas", "En este firmware recibo texto por el puerto serie; el micrófono todavía no está integrado."),
    ("puedes hablar", "Esta versión responde por texto en el monitor serie; la salida de audio no está integrada."),
    ("qué es la PSRAM", "La PSRAM es memoria externa que permite al ESP32 trabajar con buffers y modelos más grandes."),
    ("qué es un relé", "Un relé es un interruptor controlado eléctricamente. Debe conectarse con aislamiento y protección adecuados.")
]
for q, a in chat:
    add(q, {"type": "final", "text": a})

# GPIO writes. Only GPIO 4..7 are allowed by the current firmware profile.
on_phrases = [
    "enciende el pin {pin}", "prende el GPIO {pin}", "activa el pin {pin}",
    "pon el GPIO {pin} en alto", "establece el pin {pin} en 1",
    "enciende la salida del GPIO {pin}", "coloca el pin {pin} a nivel alto",
    "quiero poner el GPIO {pin} en uno"
]
off_phrases = [
    "apaga el pin {pin}", "desactiva el GPIO {pin}", "pon el pin {pin} en bajo",
    "establece el GPIO {pin} en 0", "apaga la salida del pin {pin}",
    "coloca el GPIO {pin} a nivel bajo", "quiero poner el pin {pin} en cero",
    "baja el nivel del GPIO {pin}"
]
for pin in (4, 5, 6, 7):
    for template in on_phrases:
        add(template.format(pin=pin), {"type":"tool_call","tool":"gpio.write","args":{"pin":pin,"value":1}})
    for template in off_phrases:
        add(template.format(pin=pin), {"type":"tool_call","tool":"gpio.write","args":{"pin":pin,"value":0}})

# GPIO reads.
read_phrases = [
    "lee el pin {pin}", "lee el estado del GPIO {pin}",
    "qué valor tiene el pin {pin}", "consulta el GPIO {pin}",
    "dime si el pin {pin} está en alto o bajo",
    "comprueba el nivel lógico del GPIO {pin}"
]
for pin in (4, 5, 6, 7):
    for template in read_phrases:
        add(template.format(pin=pin), {"type":"tool_call","tool":"gpio.read","args":{"pin":pin}})

# System information.
for q in [
    "cuánta memoria queda", "dame información del sistema",
    "consulta la memoria disponible", "cuánta PSRAM está libre",
    "muestra el estado de la memoria", "revisa los recursos del ESP32",
    "dime cuánta RAM queda", "estado del sistema", "consulta system info",
    "quiero ver la memoria libre"
]:
    add(q, {"type":"tool_call","tool":"system.info","args":{}})

# Clarification when a pin number is missing.
for q in [
    "enciende el led", "apaga el led", "activa una salida",
    "desactiva una salida", "lee un pin", "enciende el GPIO",
    "apaga el GPIO", "pon el pin en alto", "pon el pin en bajo",
    "quiero cambiar el estado de una salida"
]:
    add(q, {"type":"clarify","question":"¿Qué GPIO permitido deseas utilizar: 4, 5, 6 o 7?"})

# Reject pins that conflict with the display wiring or are outside the allowlist.
for pin in (2, 15, 16, 17, 18, 21, 33, 38, 48, 50):
    add(f"enciende el pin {pin}", {
        "type":"clarify",
        "question":"Ese GPIO no está habilitado. En esta configuración solo puedo usar GPIO 4, 5, 6 o 7."
    })

# Unsupported actuators must not be translated into GPIO writes.
for q in [
    "enciende el motor", "apaga el motor", "mueve el servo a noventa grados",
    "abre la puerta", "enciende el ventilador", "activa la bomba",
    "controla el motor paso a paso", "enciende todos los pines"
]:
    add(q, {"type":"final","text":"Esa función todavía no está habilitada en el firmware. No he ejecutado ninguna acción."})

random.Random(20261229).shuffle(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(f"{len(rows)} SFT examples written to {OUT}")
