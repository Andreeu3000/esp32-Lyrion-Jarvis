# ESP32 Lyrion-Jarvis

Asistente offline en español para ESP32-S3 N16R8. Usa el checkpoint conversacional **Lyrion-X Q4_0** y añade herramientas locales controladas por firmware.

> **Estado:** integración de base y pruebas de host implementadas. Falta compilar y validar el sketch en la placa física.

## Arquitectura elegida

- **Conversación:** Lyrion-X conserva su formato nativo \`Tú: ...\nLyrion:\`. El perfil inicial usa respuestas cortas (48 tokens), temperatura 0.25 y repetición 1.08.
- **Herramientas:** el firmware intercepta etiquetas como \`[LED_ON]\` y \`[LED_OFF]\`, y conserva el router determinista para órdenes directas. El modelo nunca ejecuta GPIO por sí mismo ni genera código ejecutable.
- **Personalización:** las etiquetas, GPIO, valores, habilitación y confirmaciones se editan en \`g_tool_tags[]\` dentro de \`LyrionJarvis.ino\`.
- **Seguridad:** el firmware vuelve a validar cada herramienta y cada argumento mediante una allowlist.
- **Inferencia:** motor C++ Q4_0 x Q8_0 del proyecto upstream.

No se fuerza al modelo base a generar JSON. El checkpoint original no fue entrenado para ese protocolo; los intentos de SFT pequeños dieron salidas inválidas en el runtime C++. Las respuestas de chat se envuelven en JSON desde el firmware y las herramientas se despachan de forma determinista.

## Modelo

| Campo | Valor |
|---|---:|
| Fuente | Lyrion-X Q4_0 |
| Tamaño | 5,182,263 bytes (4.94 MiB) |
| Vocabulario | 2048 |
| Dimensión | 288 |
| FFN | 896 |
| Capas | 8 |
| Atención | GQA 6/2 |
| Contexto | 256 |
| BOS / EOS | 2 / 3 |

Checkpoint original: [Lyrion-X Q4_0](https://github.com/kevinmm44z/esp32-s3-offline-llm-spanish/blob/main/LyrionX_ESP32S3_Serial/model_data/lyrion_x_q4.bin).

El workflow **Build Lyrion-Jarvis from pretrained Lyrion-X** verifica el binario, compara el tokenizer Python/C++ y ejecuta una inferencia de chat con el runtime C++ antes de publicar el artefacto \`lyrion-jarvis-q4\`.

## Herramientas habilitadas

| Comando natural | Acción |
|---|---|
| \`enciende el pin 4\` | \`gpio.write(pin=4,value=1)\` |
| \`apaga el pin 4\` | \`gpio.write(pin=4,value=0)\` |
| \`lee el pin 4\` | \`gpio.read(pin=4)\` |
| \`cuánta memoria queda\` | \`system.info()\` |

Allowlist actual: GPIO 4, 5, 6 y 7. Se rechazan pines no permitidos, peticiones ambiguas y actuadores aún no implementados. Verifica que GPIO 4..7 estén libres en el cableado real antes de conectar dispositivos.

Protocolo completo: [protocol/schema.json](protocol/schema.json).

## Instalación

1. Ejecuta el workflow **Build Lyrion-Jarvis from pretrained Lyrion-X** en GitHub Actions.
2. Descarga el artefacto \`lyrion-jarvis-q4\`.
3. Compila y sube \`firmware/LyrionJarvis/LyrionJarvis.ino\` desde Arduino IDE.
4. Graba \`lyrion-jarvis-q4.bin\` en el offset **\`0x410000\`**.
5. Reinicia y abre el monitor serie a 115200 baudios.

Configuración Arduino IDE:

- Board: ESP32S3 Dev Module
- Flash Size: 16MB (128Mb)
- Flash Mode: DIO 80MHz
- PSRAM: OPI PSRAM
- CPU: 240MHz
- Partition Scheme: Custom, con \`firmware/LyrionJarvis/partitions.csv\`
- Erase All Flash Before Sketch Upload: Disabled

No borres toda la flash: conserva la partición del modelo. La partición \`model\` empieza en \`0x410000\` y mide 8 MiB.

Guía detallada: [docs/LYRION_X_PORT.md](docs/LYRION_X_PORT.md).

## Comandos serie

- \`/info\`
- \`/chat\` perfil conversacional: temperatura 0.25 y máximo 48 tokens.
- \`/fast\` modo rápido: greedy (temperatura 0) y máximo 32 tokens; reduce el coste de muestreo y la longitud de respuesta.
- \`/temp 0.25\` perfil recomendado; \`/temp 0.0\` greedy (evita el muestreo top-p).
- \`/max 48\` longitud máxima por respuesta (rango 8..96).
- \`/rep 1.08\` penalización de repetición.

### Etiquetas de herramientas

En \`firmware/LyrionJarvis/LyrionJarvis.ino\`, edita \`g_tool_tags[]\` para cambiar el nombre de una etiqueta, acción, GPIO, valor, estado \`enabled\` o respuesta. Ejemplos: \`[LED_ON]\`, \`[LED_OFF]\`, \`[GPIO4_READ]\` y \`[SYSTEM_INFO]\`.

El modelo base no fue ajustado con un dataset de tool-calling, así que no se garantiza que emita la etiqueta correcta. El firmware reconoce etiquetas exactas y valida cada GPIO; el router local sigue siendo el camino fiable para órdenes naturales sencillas.

## Estructura

- \`firmware/LyrionJarvis/\`: sketch, motor C++ y tabla de particiones.
- \`training/\`: utilidades de tokenizer, pruebas y ajuste fino experimental.
- \`protocol/schema.json\`: contrato JSON.
- \`docs/\`: decisiones, estado y guía de instalación.
- \`datasets/\`: ejemplos SFT de herramientas.

El script \`training/finetune_lyrion_x.py\` es experimental y no se usa para generar el artefacto de producción. No usar un checkpoint ajustado hasta que pase las pruebas de generación en el runtime C++.

## Validación pendiente

Automatizado en GitHub Actions: compilación con Arduino CLI + ESP32 core 3.3.6, cabecera y tamaño del modelo, pruebas Python, paridad de tokenizer e inferencia base en host.

Pendiente en la placa: carga de firmware/modelo, latencia real, memoria libre y pruebas eléctricas de GPIO.

## Atribución

El checkpoint y el motor de inferencia se basan en el proyecto [kevinmm44z/esp32-s3-offline-llm-spanish](https://github.com/kevinmm44z/esp32-s3-offline-llm-spanish). Revisar y conservar los términos Apache-2.0 y la atribución del upstream al redistribuir sus archivos.
