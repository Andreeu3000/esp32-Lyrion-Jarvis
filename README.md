# Lyrion-Jarvis para ESP32-S3 N16R8

Asistente conversacional local en español para ESP32-S3 con 16 MB de flash y 8 MB de OPI PSRAM.

## Objetivo de esta rama

Crear **Lyrion-Jarvis**, un asistente tecnológico profesional, natural y claro, partiendo del checkpoint conversacional Lyrion-X Q4_0. Esta versión se centra exclusivamente en conversación: el dataset no incluye llamadas a herramientas, etiquetas de acciones ni comandos GPIO, y el sketch no ejecuta herramientas del modelo.

## Modelo base y compatibilidad

Se conserva la arquitectura y el tokenizer del checkpoint original:

| Parámetro | Valor |
|---|---:|
| Formato | OSOB Q4_0 |
| Tamaño del modelo base | 5,182,263 bytes |
| Vocabulario | 2048 |
| Dimensión | 288 |
| FFN | 896 |
| Capas | 8 |
| Atención | GQA 6/2 |
| Contexto | 256 |
| BOS / EOS | 2 / 3 |

Checkpoint original: [Lyrion-X Q4_0](https://github.com/kevinmm44z/esp32-s3-offline-llm-spanish/blob/main/LyrionX_ESP32S3_Serial/model_data/lyrion_x_q4.bin).

El ajuste importa los pesos Q4_0 y el tokenizer originales. La exportación conserva la cabecera OSOB, las dimensiones, el vocabulario y el orden de tensores. El script comprueba primero que importar y volver a exportar el modelo base reproduce el archivo byte por byte.

## Entrenamiento conversacional

El dataset inicial de 87 ejemplos, incluidos intercambios de varios turnos, está en `datasets/sft/conversation.jsonl`. Cada línea contiene `prompt` y `completion`, con el formato de roles original `Tú:` / `Lyrion:`.

El script:
- utiliza únicamente ejemplos conversacionales en español;
- rechaza etiquetas de herramientas conocidas;
- simula cuantización Q4_0 de los pesos y Q8_0 de las activaciones durante el ajuste;
- también simula Q4_0 en los embeddings, que el firmware almacena cuantizados;
- separa entrenamiento y validación de forma reproducible;
- mide la pérdida de validación antes y después del ajuste;
- conserva el mejor checkpoint y aplica parada temprana;
- exporta el modelo a `output/lyrion-jarvis-q4.bin`, con límite de 8 MiB.

Instalación de dependencias:

```bash
python -m pip install -r training/requirements.txt
```

Entrenamiento desde la raíz del repositorio:

```bash
python training/finetune_lyrion_x.py \
  --base-bin ./lyrion_x_q4.bin \
  --dataset datasets/sft/conversation.jsonl \
  --steps 300 \
  --batch-size 4 \
  --lr 0.00002
```

El script imprime la pérdida de validación base y la mejor pérdida posterior. Una pérdida menor no demuestra por sí sola que el diálogo sea mejor: antes de publicar el binario también hay que comparar respuestas reales con un conjunto de pruebas fijo en el runtime C++.

Tras integrar esta rama en `main`, el workflow **Train Lyrion-Jarvis conversational model** descarga y verifica el checkpoint original, ejecuta el ajuste y publica `lyrion-jarvis-conversational-candidate`. El workflow **Build Lyrion-Jarvis firmware** compila el sketch usando `partitions.csv` del proyecto.

**El dataset actual es una primera versión curada, no un corpus masivo.** El ajuste puede mejorar el estilo, pero no aumenta la capacidad fundamental del modelo ni garantiza razonamiento avanzado. Si la validación o las pruebas de conversación empeoran, no se debe instalar el nuevo binario.

## Optimización de inferencia ESP32-S3

En esta rama, los buffers pequeños y de acceso frecuente se asignan primero en SRAM interna: activaciones, logits, cuantización Q8, tablas RoPE, vocabulario y metadatos. El blob de pesos y las cachés KV permanecen en PSRAM. Si la SRAM interna no alcanza, el asignador vuelve a PSRAM para mantener compatibilidad.

Esto es una optimización medible, no una promesa de velocidad. La siguiente etapa es perfilar cuantización, producto punto Q4_0 × Q8_0, atención, tokenizer y sincronización de núcleos en la placa real. El monitor serie ahora separa tiempo de forward, matmul, cuantización, tokenizer y sampler para identificar el cuello de botella sin adivinar.

Referencias técnicas:
- [ESP32-S3 Technical Reference Manual: instrucciones SIMD PIE](https://documentation.espressif.com/esp32-s3_technical_reference_manual_en.pdf)
- [ESP-NN: kernels optimizados para ESP32-S3](https://github.com/espressif/esp-nn)
- [ESP-DSP: funciones DSP optimizadas para ESP32-S3](https://github.com/espressif/esp-dsp)

ESP-NN ofrece kernels int8 optimizados, pero no se puede conectar directamente al formato Q4_0 actual sin una conversión de pesos y una validación numérica. No se ha sustituido el kernel Q4 por ESP-NN en esta rama.

## Firmware

Archivo principal: `firmware/LyrionJarvis/LyrionJarvis.ino`.

El prompt del firmware define una personalidad tecnológica profesional y desactiva el uso de etiquetas o llamadas a herramientas. La salida de conversación se envuelve en el protocolo JSON `final` existente.

Configuración Arduino IDE:

- Board: ESP32S3 Dev Module
- Flash Size: 16MB (128Mb)
- Flash Mode: DIO 80MHz
- PSRAM: OPI PSRAM
- CPU: 240MHz
- Partition Scheme: `firmware/LyrionJarvis/partitions.csv`
- Erase All Flash Before Sketch Upload: Disabled

La partición `model` empieza en `0x410000` y mide 8 MiB. No borres toda la flash al actualizar el sketch.

## Estado

- [x] Dataset conversacional inicial sin herramientas.
- [x] Ajuste fino warm-start desde Lyrion-X Q4_0.
- [x] Validación base/final y parada temprana en el script.
- [x] Buffers calientes priorizados en SRAM interna.
- [x] Prompt del firmware orientado a conversación profesional y sin ejecución de herramientas.
- [x] Memoria breve del último intercambio; `/reset` la borra.
- [ ] Ejecutar el entrenamiento y revisar pérdidas.
- [ ] Comparar respuestas base y ajustadas en PC con el runtime C++.
- [ ] Compilar el sketch y validar en la placa.
- [ ] Medir tokens/s, memoria y latencia antes/después en el ESP32-S3.

Hasta completar estas pruebas, el binario de producción sigue siendo el Lyrion-X original. No se debe instalar un modelo nuevo todavía.

## Atribución

El checkpoint y parte del motor de inferencia se basan en [kevinmm44z/esp32-s3-offline-llm-spanish](https://github.com/kevinmm44z/esp32-s3-offline-llm-spanish). Conserva la atribución y los términos de licencia del proyecto upstream al redistribuir sus componentes.
