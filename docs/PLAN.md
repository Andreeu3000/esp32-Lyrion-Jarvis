# Plan de desarrollo

## Estado actual

- [x] Reutilizar el checkpoint Lyrion-X Q4_0 publicado.
- [x] Verificar cabecera OSOB y arquitectura exacta.
- [x] Confirmar que el tokenizer Python coincide con el tokenizer C++.
- [x] Ejecutar el modelo original en el runtime C++ de host.
- [x] Mantener el motor C++ de inferencia de Lyrion.
- [x] Integrar chat nativo y router determinista de herramientas en firmware.
- [x] Restringir GPIO a una allowlist y rechazar acciones ambiguas.
- [x] Compilar sketch con Arduino CLI + ESP32 core 3.3.6 y opciones DIO/OPI/16MB.
- [ ] Grabar modelo en 0x410000 y validar en ESP32-S3 N16R8.
- [ ] Medir tokens/s y PSRAM libre en placa.

## Arquitectura de producción

Lyrion-X genera texto conversacional con su prompt nativo. El firmware decide si una entrada coincide con una herramienta permitida; si no, llama al modelo. El firmware envuelve las respuestas finales y los resultados de herramientas en JSON.

No se exige JSON al modelo base. El checkpoint no fue entrenado para ese formato y los intentos de SFT pequeños no superaron las pruebas del runtime C++.

## Entrenamiento experimental futuro

1. Conseguir checkpoint F16 del mismo modelo y tokenizer.
2. Construir pruebas de equivalencia de logits entre PyTorch y C++.
3. Preparar un dataset mucho mayor de conversación y herramientas.
4. Simular cuantización Q4_0 de pesos y Q8_0 de activaciones durante el entrenamiento.
5. Evaluar con prompts no vistos y con el runtime C++ real.
6. Publicar un modelo especializado solo si supera pruebas de JSON válido y exactitud de herramientas sin degradar conversación.

No sustituir el checkpoint de producción por una salida de entrenamiento que no pase estas pruebas.
