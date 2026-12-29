# Port de Lyrion-X a Lyrion-Jarvis

## Decisión de arquitectura

La versión funcional usa el checkpoint publicado de **Lyrion-X Q4_0** sin modificar sus pesos ni su tokenizer. El firmware mantiene el formato JSON hacia el exterior, pero el modelo conversa con su prompt nativo:

\`Tú: mensaje\\nLyrion:\`

Esto es intencional. Lyrion-X fue entrenado para conversación, no para obedecer un prompt largo que le exija emitir JSON. Los intentos de SFT con el conjunto pequeño actual generaron salidas inválidas en el runtime C++; no se publican como modelo listo.

La selección de herramientas se hace antes de llamar al LLM, mediante un router determinista y una allowlist cerrada. Así se conserva la calidad conversacional del checkpoint original y el modelo no decide directamente qué GPIO manipular.

## Modelo y formato

- Archivo final: \`output/lyrion-jarvis-q4.bin\`
- Fuente: [Lyrion-X Q4_0 upstream](https://github.com/kevinmm44z/esp32-s3-offline-llm-spanish/blob/main/LyrionX_ESP32S3_Serial/model_data/lyrion_x_q4.bin)
- Tamaño esperado: 5,182,263 bytes (4.94 MiB)
- OSOB v1, Q4_0, bloque 32
- Vocabulario 2048
- Dimensión 288, FFN 896
- 8 capas, GQA 6/2
- Contexto 256, BOS 2, EOS 3

El workflow verifica la cabecera, la paridad del tokenizer Python/C++ y una inferencia real con el runtime C++ antes de empaquetar el archivo. El artefacto se llama \`lyrion-jarvis-q4\`.

## Herramientas

El firmware genera internamente llamadas JSON y las valida otra vez en \`dispatch_json()\`.

| Intención | Herramienta | Parámetros |
|---|---|---|
| Encender GPIO | \`gpio.write\` | \`pin\`, \`value=1\` |
| Apagar GPIO | \`gpio.write\` | \`pin\`, \`value=0\` |
| Leer GPIO | \`gpio.read\` | \`pin\` |
| Consultar memoria/estado | \`system.info\` | \`{}\` |

Allowlist actual: GPIO 4, 5, 6 y 7. No se permite que el LLM amplíe esa lista. Los pines de pantalla y backlight usados por la configuración ILI9488 (15, 16, 17, 18 y 21) quedan fuera.

El router exige un pin explícito y una sola acción por mensaje. Si faltan datos o la petición es ambigua, devuelve \`clarify\`. Los motores, servos, bombas y otros actuadores no están habilitados.

## Arduino IDE

Usar la configuración que ya arranca correctamente en la placa:

- Board: ESP32S3 Dev Module
- Flash Size: 16MB (128Mb)
- Flash Mode: DIO 80MHz
- PSRAM: OPI PSRAM
- CPU: 240MHz
- Partition Scheme: Custom, usando \`firmware/LyrionJarvis/partitions.csv\`
- Erase All Flash Before Sketch Upload: Disabled

No cambiar el mapa de particiones ni borrar toda la flash.

## Grabación

1. Ejecutar el workflow **Build Lyrion-Jarvis from pretrained Lyrion-X**.
2. Descargar el artefacto \`lyrion-jarvis-q4\`.
3. Subir el sketch desde Arduino IDE.
4. Grabar \`lyrion-jarvis-q4.bin\` en el offset **\`0x410000\`** con esptool/WebSerial.
5. Reiniciar y abrir el monitor serie a 115200 baudios.

La partición \`model\` empieza en \`0x410000\` y mide \`0x800000\` (8 MiB), por lo que el checkpoint cabe sin cambiar particiones.

## Comandos de prueba

- \`/info\`
- \`/temp 0.6\` para conversación
- \`/temp 0.0\` para generación determinista
- \`enciende el pin 4\`
- \`apaga el pin 4\`
- \`lee el pin 4\`
- \`cuánta memoria queda\`
- \`enciende el led\` debe pedir el número de GPIO.

Verificar primero que GPIO 4..7 estén libres en el cableado real antes de conectar cargas. No conectar motores directamente a un GPIO; usar driver, transistor o módulo adecuado.

## Estado de validación

Automatizado en GitHub Actions:
- Compilación del sketch con Arduino CLI y ESP32 core 3.3.6.
- Cabecera y tamaño del checkpoint.
- Pruebas Python existentes.
- Paridad del tokenizer entre Python y C++.
- Inferencia conversacional del checkpoint original mediante el runtime C++.
- Tamaño final dentro de la partición de 8 MiB.

Pendiente en hardware:
- Compilar el sketch en la instalación Arduino IDE del usuario.
- Flashear firmware y modelo en la placa.
- Confirmar latencia, memoria libre y funcionamiento eléctrico de los GPIO.

El ajuste fino de \`training/finetune_lyrion_x.py\` queda experimental. No usar sus salidas hasta que pasen las mismas pruebas de generación en el runtime C++.
