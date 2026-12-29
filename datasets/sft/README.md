# Dataset conversacional de Lyrion-Jarvis

`conversation.jsonl` contiene ejemplos semilla en español con dos campos:

- `prompt`: conversación anterior que termina en `Lyrion:`.
- `completion`: respuesta del asistente, sin repetir el marcador de rol.

Criterios:
- tono profesional, natural, preciso y conversacional;
- respuestas claras y generalmente breves;
- reconocer incertidumbre y limitaciones;
- explicaciones técnicas correctas y seguras;
- sin llamadas a herramientas, etiquetas GPIO ni acciones externas.

El conjunto actual es una base curada pequeña para validar el pipeline de ajuste, no un corpus suficiente para convertir un modelo de 8.5 millones de parámetros en un asistente general avanzado. Antes de ampliar el entrenamiento, revisa las respuestas, elimina duplicados y añade ejemplos reales de evaluación. Mantén un conjunto de validación separado y no entrenes sobre las preguntas de prueba.
