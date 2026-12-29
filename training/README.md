# Entrenamiento de Lyrion-Jarvis desde cero

Todos los pesos se inicializan aleatoriamente. No se importan checkpoints ni pesos de Lyrion-X, OSOB u otro modelo.

## Arquitectura

Transformer causal con RMSNorm, RoPE intercalado, GQA y SwiGLU. Configuración inicial: 8 capas, dimensión 256, FFN 768, 8 cabezas y 2 KV heads; contexto de 128 tokens y vocabulario BPE de hasta 2048 entradas. Los tokens byte fallback cubren los 256 bytes y \`Tú:\` / \`Lyrion:\` son tokens especiales type=4.

## Datos

Añade texto español UTF-8 a \`datasets/pretrain/*.txt\`. Ejecuta \`python training/generate_sft.py\` y revisa/amplía \`datasets/sft/tools.jsonl\`.

El corpus incluido es solo una semilla técnica. No basta para aprender español general ni producir un asistente competente. Para eso se necesita un corpus amplio, diverso, deduplicado y con licencia compatible, además de evaluación humana.

## Entrenar y exportar

\`\`\`bash
python -m pip install -r training/requirements.txt
python training/generate_sft.py
python -m unittest discover -s training/tests -v
python training/lyrion_jarvis.py train --pretrain-steps 1000 --sft-steps 300 --batch-size 4
python training/lyrion_jarvis.py export
\`\`\`

Se guardan checkpoints y modelo en \`output/\`. Para reanudar, añade \`--resume\`. GitHub Actions estándar usa CPU, no GPU dedicada.

## Formato binario

El exportador escribe el header little-endian de 64 bytes, tokenizer (float32 score, uint8 type, uint8 len, UTF-8), embeddings Q4_0, output norm F32, LM head Q4_0 y matrices por capa en el orden de \`oso_init_from_buffer\`. Q4_0 usa bloques de 32 pesos, escala FP16 y 16 bytes empaquetados. El header usa flags=1 para el prefijo SentencePiece \`▁\`.

## Validación pendiente

Las pruebas Python cubren tokens especiales, fallback UTF-8, prioridades BPE, bloques Q4 y tamaño del header. Todavía falta la prueba de paridad exacta contra \`oso_encode\`, carga real en ESP32, tamaño final en la partición y evaluación de respuestas/herramientas. Un archivo que cumple el formato no implica que el modelo haya aprendido lenguaje.
