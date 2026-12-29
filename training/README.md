# Entrenamiento de Lyrion-Jarvis desde cero

Este pipeline inicializa todos los pesos aleatoriamente. No carga ni reutiliza pesos de Lyrion-X, OSOB ni otro checkpoint externo.

## Arquitectura

- Transformer causal tipo Llama: RMSNorm, RoPE intercalado, GQA y SwiGLU.
- 8 capas, dimensión 256, FFN 768, 8 cabezas / 2 KV heads.
- Contexto inicial de 128 tokens.
- BPE de hasta 2048 entradas con byte fallback UTF-8.
- Exportación al OsoHeader de 64 bytes y bloques Q4_0 del runtime C++.

La configuración busca ajustarse al ESP32-S3 N16R8. El tamaño se mide al exportar y debe caber en la partición de 8 MiB. La carga y paridad todavía deben probarse físicamente.

## Datos

- Añade texto español UTF-8 a datasets/pretrain/*.txt.
- Ejecuta python training/generate_sft.py para crear ejemplos semilla.
- Revisa y amplía datasets/sft/tools.jsonl con conversaciones variadas y ejemplos correctos de herramientas.
- No incluyas datos privados ni credenciales.

El corpus incluido es una semilla técnica, no basta para enseñar español general ni producir un asistente competente. Más pasos no compensan datos pobres.

## Entrenamiento

Instala training/requirements.txt y ejecuta:

    python training/generate_sft.py
    python training/lyrion_jarvis.py train --pretrain-steps 1000 --sft-steps 300 --batch-size 4
    python training/lyrion_jarvis.py export

Se guardan output/checkpoint.pt, output/model.pt, output/tokenizer.json y output/lyrion-jarvis-q4.bin. Para reanudar, añade --resume.

## GitHub Actions

En Actions ejecuta el workflow Train Lyrion-Jarvis from scratch. El runner estándar usa CPU, no una GPU dedicada. El BIN se publica como artefacto de esa ejecución.

Para un entrenamiento serio hay que incorporar un corpus español amplio, diverso y con licencia compatible. La primera ejecución valida el pipeline, no certifica calidad conversacional.

## Formato

El exportador escribe el header little-endian de 64 bytes, entradas tokenizer (float32 score, uint8 type, uint8 len y UTF-8), embeddings Q4_0, normas F32, LM head Q4_0 y pesos por capa en el orden que espera oso_init_from_buffer. Q4_0 usa bloques de 32 pesos, escala FP16 y 16 bytes empaquetados.

El modelo no se considera definitivo hasta superar pruebas de paridad de tokenización, validación de JSON y carga/inferencia en el ESP32.
