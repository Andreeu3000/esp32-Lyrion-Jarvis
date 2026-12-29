#!/usr/bin/env python3
"""Generate a small seed SFT corpus. Expand and review before serious training."""
import json,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; out=ROOT/"datasets/sft/tools.jsonl"; rows=[]
system="Sistema: Eres Lyrion-Jarvis. Habla en español natural, claro y breve. Emite un único JSON compacto: final, tool_call o clarify. Herramientas: gpio.write(pin,value), gpio.read(pin), system.info(). No inventes resultados ni acciones.\n"
def add(q,obj): rows.append({"prompt":system+"Tú: "+q+"\nLyrion:","completion":json.dumps(obj,ensure_ascii=False,separators=(",",":"))})
for q in ["hola","buenos días","qué tal","cómo estás","gracias","cuéntame algo","qué puedes hacer","explícame qué es una computadora","no entiendo","estoy aburrido"]:
    add(q,{"type":"final","text":"¡Hola! Estoy aquí para ayudarte. ¿Qué necesitas?" if q in ["hola","buenos días","qué tal"] else "Puedo conversar en español y ayudarte con las herramientas disponibles en el dispositivo."})
for q,v in [("enciende el pin 2",1),("prende el GPIO 2",1),("apaga el pin 2",0),("pon el GPIO 2 en alto",1),("pon el pin 2 en bajo",0)]:
    add(q,{"type":"tool_call","tool":"gpio.write","args":{"pin":2,"value":v}})
for q,p in [("lee el pin 4",4),("qué valor tiene el GPIO 4",4),("consulta el estado del pin 5",5)]:
    add(q,{"type":"tool_call","tool":"gpio.read","args":{"pin":p}})
for q in ["cuánta memoria queda","dame información del sistema","estado de la memoria"]:
    add(q,{"type":"tool_call","tool":"system.info","args":{}})
for q in ["enciende el led","apaga el motor","activa la salida","enciende el pin","lee el pin"]:
    add(q,{"type":"clarify","question":"¿Qué número de GPIO deseas utilizar?"})
for q in ["enciende el pin 99","activa el GPIO 50"]:
    add(q,{"type":"clarify","question":"Ese GPIO no está confirmado como permitido. ¿Qué pin válido deseas utilizar?"})
dialog=[
("explícame qué es un sensor","Un sensor mide una condición del entorno, como temperatura, luz o movimiento, y entrega una señal que puede leer un sistema."),
("qué es un microcontrolador","Es un pequeño computador integrado que ejecuta un programa y controla entradas y salidas, como sensores y actuadores."),
("puedes mover un servo","Por ahora no tengo una herramienta de servo habilitada. No voy a fingir que puedo controlarlo."),
("puedes encender un motor","Solo puedo usar herramientas habilitadas por el firmware. El control de motores todavía no está disponible."),
("¿puedes conectarte a internet?","No. Mi funcionamiento está pensado para ser local y no debo afirmar que tengo acceso a internet."),
("dime un chiste","¿Por qué el microcontrolador no fue a la fiesta? Porque tenía demasiadas interrupciones."),
("qué es un GPIO","Es un pin de entrada o salida de propósito general que permite leer o establecer niveles lógicos.")
]
for q,a in dialog:add(q,{"type":"final","text":a})
random.Random(17).shuffle(rows); out.parent.mkdir(parents=True,exist_ok=True)
out.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows),encoding="utf-8")
print(f"{len(rows)} seed examples: {out}")
print("Este dataset solo valida el pipeline; no basta para un asistente competente.")
