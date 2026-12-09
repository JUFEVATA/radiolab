# RadioLab IA — front en Streamlit para el modelo de Teachable Machine

Uso **educativo**. No es un dispositivo médico ni sirve para diagnosticar.

## Contenido
- `app.py` — la aplicación.
- `requirements.txt` — librerías (`streamlit`, `tensorflow`, `tf-keras`, `pillow`, `numpy`, `pandas`).
- `keras_model.h5` + `labels.txt` — modelo de ejemplo entrenado en Teachable Machine con 4 clases
  (COVID-19, Saludable, Neumonía viral, Neumonía bacteriana; 133 radiografías por clase).
  Si están junto a `app.py`, la app los carga sola. También puedes subir los tuyos desde la barra lateral.

## Qué hace
- **Probar imágenes**: sube una o varias radiografías y muestra la clase, la confianza y las probabilidades.
- **Evaluar con carpeta de prueba**: sube un `.zip` con una subcarpeta por clase (por ejemplo la carpeta
  *Prueba Data* descargada de Drive) y calcula exactitud, matriz de confusión y la lista de errores.

Usa el mismo preprocesamiento del código de ejemplo de Teachable Machine (recorte a 224×224 y normalización a [-1, 1]).

## Dos detalles del modelo que exporta Teachable Machine
1. **labels.txt recortado.** Teachable Machine corta los nombres largos (`2 Neumonía vir...`).
   Ábrelo con un editor de texto y escribe los nombres completos.
2. **Versión de Keras.** El `.h5` se guarda con Keras 2. Las versiones nuevas de TensorFlow traen Keras 3, que no lo abre.
   Por eso `requirements.txt` incluye `tf-keras` (Keras 2), y la app lo usa para cargar el modelo.

## Publicarla gratis (sin instalar nada en el PC)
1. Crea un repositorio en GitHub y sube todos los archivos de esta carpeta.
2. Entra a https://share.streamlit.io con tu cuenta de GitHub → **Create app** → elige el repositorio y `app.py`.
   En **Advanced settings** elige Python 3.13 (versión con la que se probó) → **Deploy**.
3. Comparte el enlace `https://<tu-app>.streamlit.app`.

## Correrla en tu computador (opcional)
```bash
pip install -r requirements.txt
streamlit run app.py
```
