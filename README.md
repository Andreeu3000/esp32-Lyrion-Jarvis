# ESP32 Lyrion Jarvis

Asistente local en español para ESP32-S3 N16R8, basado en la familia de nano-LLMs Lyrion. Objetivo: conversación breve y natural + selección de herramientas mediante JSON estricto, con ejecución validada por firmware.

> **Estado: fase de diseño y validación de base.** Este repositorio todavía no contiene un modelo Jarvis entrenado ni firmware funcional integrado. No confundas los modelos originales Lyrion-X/OSOB con un modelo especializado que aún debemos entrenar.

## Objetivos

- Conversación breve en español.
- Interpretación de instrucciones sencillas para GPIO, PWM, sensores y servos.
- Salida estructurada JSON de una sola línea.
- Runtime offline en ESP32-S3 N16R8 (16 MB Flash, 8 MB OPI PSRAM).
- Validación determinista de cada llamada a herramienta en el firmware.
- Mantener compatibilidad con el motor C++ Lyrion siempre que las pruebas lo permitan.

## Diseño de alto nivel

```text
Usuario
  |
  v
Prompt + historial compacto
  |
  v
Lyrion-Jarvis (modelo causal pequeño)
  |
  v
JSON de una sola línea
  |
  v
Parser estricto + esquema + allowlist
  |                         |
  | final                   | tool_call
  v                         v
Mostrar respuesta       Validar argumentos
                            |
                      ¿requiere permiso?
                            |
                       Ejecutar tool
                            |
                       tool_result
                            |
                       siguiente turno
```

El modelo nunca ejecuta código, shell ni acceso directo a pines. Solo propone una acción. El firmware es la autoridad.

## Protocolo de salida

Respuesta normal:

```json
{"type":"final","text":"hola, ¿en qué te ayudo?"}
```

Llamada a herramienta:

```json
{"type":"tool_call","tool":"gpio.write","args":{"pin":2,"value":1}}
```

Aclaración:

```json
{"type":"clarify","question":"¿qué pin deseas controlar?"}
```

Resultado de herramienta enviado de vuelta al modelo:

```json
{"type":"tool_result","tool":"gpio.write","ok":true,"data":{"pin":2,"value":1}}
```

Ver [protocol/schema.json](protocol/schema.json) y [docs/PLAN.md](docs/PLAN.md).

## Familia Lyrion como punto de partida

La documentación pública de la familia describe:

| Modelo | Parámetros | Capas | Dimensión | Atención | Contexto | Binario ESP32 |
|---|---:|---:|---:|---|---:|---:|
| Lyrion-X | 8.56 M | 8 | 288 | GQA 6/2 | 256 | 4.94 MiB |
| Lyrion-OSOB | 7 M | 8 | 256 | MHA 4/4 | 128 | 4.05 MiB |

Repositorio upstream: https://github.com/kevinmm44z/esp32-s3-offline-llm-spanish  
Modelos: https://huggingface.co/lyrionx/Lyrion-ESP32-ES-GGUF

Los números anteriores describen los modelos publicados, no Jarvis. La compatibilidad del tokenizer, los tensores y el conversor debe verificarse antes de modificar pesos.

## Estructura prevista

- `docs/`: arquitectura, plan, pruebas y decisiones.
- `protocol/`: contrato JSON versionado.
- `training/`: preparación, validación y entrenamiento en PC.
- `datasets/`: formato y particiones de datos (no subir datos privados).
- `tools/`: conversión, inspección y evaluación.
- `firmware/`: integración del motor C++ y dispatcher de herramientas para ESP32.
- `models/`: manifiestos y checksums; no subir checkpoints pesados al Git normal.

## Desarrollo

1. Validar carga de Lyrion-X F16 GGUF en Transformers.
2. Comprobar equivalencia exacta del tokenizer Python y el tokenizer C++ original.
3. Reproducir inferencia base y guardar checkpoint de trabajo.
4. Preparar dataset conversacional + tool calling y separar train/validation/test.
5. Entrenar y evaluar antes de cuantizar.
6. Convertir al formato Q4_0 del runtime original.
7. Integrar protocolo y dispatcher en firmware.
8. Medir memoria, latencia, tasa de JSON válido y exactitud de herramientas en la placa.

No se considera listo hasta superar pruebas en PC y en el ESP32 físico.

## Seguridad

- Allowlist cerrada de herramientas.
- Validación de tipo, rango y pin permitido.
- Pines reservados/excluidos configurables por placa.
- Límites de PWM, servo y duración.
- Confirmación explícita para acciones con movimiento o riesgo.
- Parada de emergencia independiente del LLM.
- Rechazar JSON incompleto, campos desconocidos, valores fuera de rango y llamadas múltiples no autorizadas.

## Licencia y atribución

El código de este repositorio se desarrollará de forma independiente. La familia Lyrion publica sus modelos bajo Apache-2.0 según sus model cards; antes de copiar archivos de código upstream se revisará y conservará su licencia y atribución correspondientes.
