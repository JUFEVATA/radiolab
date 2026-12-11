# 🩻 RadioLab IA · MLOps Lab

Clasificador educativo de radiografías de tórax (COVID-19, neumonía bacteriana, neumonía viral y sano), entrenado en **Teachable Machine** y convertido en un pequeño laboratorio de **MLOps**: versiones, seguimiento de experimentos, comparación y servicio de inferencia.

> ⚠️ **Prototipo educativo.** No es un dispositivo médico y sus resultados **no son un diagnóstico**. Usa solo imágenes públicas y desidentificadas.

## Estructura del proyecto

```
radiolab/
├── app.py                       ← app de Streamlit (selector de versiones, predicción, comparación, evaluación)
├── radiolab_core.py             ← contrato de inferencia: carga, preprocesamiento e inferir()
├── requirements.txt             ← dependencias fijadas (Python 3.13)
├── .streamlit/config.toml       ← tema visual
├── models/
│   ├── registro.json            ← versiones, métricas y versión recomendada
│   ├── contrato_inferencia.json ← entrada → procesamiento → modelo → salida
│   ├── v1/  keras_model.h5 · labels.txt · metadata.json   (Teachable Machine, original)
│   ├── v2/  keras_model.h5 · labels.txt · metadata.json   (cabeza reentrenada en Colab)
│   └── v3/  keras_model.h5 · labels.txt · metadata.json   (fine-tuning parcial)
├── notebooks/
│   └── Clase8_RadioLab_MLOps.ipynb   ← laboratorio completo en Google Colab
└── docs/
    └── GUION_CLASE8.md          ← guion de la clase de 180 minutos
```

## 1 · Abrir el notebook en Colab (sin instalar nada)

Abre este enlace (funciona cuando el notebook está en la rama `main`):

```
https://colab.research.google.com/github/JUFEVATA/radiolab/blob/main/notebooks/Clase8_RadioLab_MLOps.ipynb
```

1. `Entorno de ejecución → Cambiar tipo de entorno de ejecución → CPU` (no hace falta GPU).
2. **Datos:** abre la carpeta de Drive que compartió el profesor → **Organizar → Agregar acceso directo → Mi unidad**.
3. **Weights & Biases (opcional):** crea una cuenta gratuita en https://wandb.ai (ahora hace parte de CoreWeave Forge; la página puede llevarte a forge.coreweave.com), copia tu clave en https://wandb.ai/authorize
   y guárdala en Colab en **🔑 Secretos** con el nombre `WANDB_API_KEY` (activa *Acceso al notebook*).
   Sin cuenta, usa `MODO_WANDB = "offline"`; el notebook también guarda un registro local y, si quieres, en MLflow.
4. `Entorno de ejecución → Ejecutar todas`. En CPU tarda unos 6 a 8 minutos (instalación, lectura de imágenes desde Drive y dos entrenamientos de 1 minuto).

Al final se descarga `radiolab_models.zip` con la carpeta `models/`.

## 2 · Publicar la app en Streamlit Community Cloud (gratis)

1. Sube a tu repositorio la carpeta `models/` (en GitHub: **Add file → Upload files** → arrastra la carpeta → **Commit changes**).
2. Entra a https://share.streamlit.io con tu cuenta de GitHub → **Create app** → elige el repositorio y `app.py`.
3. En **Advanced settings** elige **Python 3.13** (Community Cloud no lee `runtime.txt`; la versión se elige ahí) → **Deploy**.

Correrla en un computador (opcional): `pip install -r requirements.txt` y `streamlit run app.py`.

## Qué hace la app

| Pestaña | Qué muestra |
|---|---|
| 🔍 Predecir | Imagen, clase, confianza, tiempo de inferencia, gráfico de probabilidades y la respuesta JSON del servicio. Opción para comparar la misma imagen en todas las versiones. |
| 📊 Comparar versiones | Exactitud, precisión, recall y F1 (prueba completa y limpia), hiperparámetros, parámetros entrenables, tiempo, recall por clase y matrices de confusión. |
| 🧪 Evaluar con ZIP | Evalúa la versión elegida con una carpeta de prueba comprimida (una subcarpeta por clase). |
| 📄 Contrato y metadatos | Contrato de inferencia, orden de etiquetas y `metadata.json` de la versión. |

## Contrato de inferencia

| Paso | Detalle |
|---|---|
| Entrada | Imagen PNG, JPG, JPEG, BMP o WEBP de al menos 64 px por lado |
| Procesamiento | RGB → recorte centrado a 224×224 (`ImageOps.fit`, LANCZOS) → píxeles a [-1, 1] (`x / 127.5 - 1`) |
| Modelo | Keras 2 `.h5` (se abre con `tf-keras`), 4 salidas softmax en el orden de `labels.txt` |
| Salida | `clase`, `confianza`, `probabilidades` (las 4 clases), `version`, `tiempo_ms`, `aviso` |

## Resultados de referencia (versiones incluidas en `models/`)

Misma prueba para las tres versiones: 40 imágenes de `Prueba Data`. **10 de ellas (todas las de COVID-19) son copias exactas de imágenes de entrenamiento**, por eso también se reporta la *prueba limpia* (30 imágenes, sin COVID-19).

| Versión | Qué es | Exactitud | F1 macro | F1 macro (limpia) | Parámetros entrenados |
|---|---|---|---|---|---|
| v1 ⭐ | Teachable Machine (original) | 75,0 % | 0,723 | 0,647 | desconocido |
| v2 | Cabeza reentrenada (lr 1e-4, lote 32, 10 épocas, 76 s) | 72,5 % | 0,717 | 0,622 | 128.500 |
| v3 | Fine-tuning parcial (10 capas, lr 1e-5, 7 épocas, 58 s) | 70,0 % | 0,693 | 0,591 | 312.516 |

Ninguna versión nueva supera a V1 más allá del ruido (una imagen = 2,5 puntos), así que V1 sigue siendo la recomendada. La validación da 96–98 % porque V1 ya había visto esas imágenes en Teachable Machine.
Las versiones v2 y v3 se entrenaron en Google Colab (CPU, TensorFlow 2.21, semilla 42). Con otras versiones de librerías la partición y los números pueden variar un poco: ese es otro motivo para registrar el entorno de cada versión.

## Dos detalles del modelo de Teachable Machine
1. **labels.txt recortado** (`Pneumo Bacte...`): la app y el notebook limpian los nombres por palabras clave sin cambiar el orden.
2. **Keras 3 no abre el `.h5`**: por eso se usa `tf-keras` en la misma versión de TensorFlow.

Datos: conjunto público de radiografías de tórax desidentificadas, usado solo con fines educativos.
