# RadioLab · laboratorio de MLOps (sesiones 8 y 9)

Clasificador educativo de radiografías de tórax con cuatro clases: COVID-19, neumonía bacteriana, neumonía viral y sano. El modelo se entrenó en **Teachable Machine** y en este laboratorio se evalúa, se registra, se crean versiones nuevas, se comparan y se publica una app para usarlas.

> **Prototipo educativo.** No es un dispositivo médico y sus resultados no son un diagnóstico. Usa solo imágenes públicas y desidentificadas.

## Qué trae este repositorio

```
radiolab/
├── app.py                          app de Streamlit (sesión 8: el modelo vive dentro de la app)
├── radiolab_core.py                contrato de inferencia: cargar el modelo, preparar la imagen e inferir()
├── requirements.txt                librerías de app.py (Python 3.13)
├── api.py                          sesión 9 · servicio de inferencia con FastAPI (usa los .tflite)
├── requirements-api.txt            sesión 9 · librerías de la API (sin TensorFlow)
├── app_cliente.py                  sesión 9 · app de Streamlit que le pide las predicciones a la API
├── requirements-cliente.txt        sesión 9 · librerías de la app cliente
├── render.yaml                     sesión 9 · los dos servicios descritos como código (Blueprint de Render)
├── keras_model.h5                  modelo de Teachable Machine (versión v1)
├── labels.txt                      orden de las clases del modelo
├── .streamlit/config.toml          tema de la app (colores y tipografía)
├── static/                         tipografía Atkinson Hyperlegible (licencia SIL OFL) e ícono
└── notebooks/
    ├── Clase8_RadioLab_MLOps.ipynb laboratorio completo en Google Colab
    └── Clase9_Exportar_TFLite.ipynb convierte tus versiones .h5 a .tflite (solo si subiste las tuyas)
```

Cada carpeta `models/vN/` trae `keras_model.h5` (para la app de la sesión 8) y `model.tflite` (para la API de la sesión 9).

La carpeta `models/` **no viene incluida**: la genera cada estudiante con el notebook y la sube a su fork.

## Paso 1 · Hacer tu fork

1. Inicia sesión en GitHub (o crea una cuenta gratuita en https://github.com/signup).
2. En esta página, clic en **Fork** (arriba a la derecha) → **Create fork**.
3. Tu copia queda en `https://github.com/TU_USUARIO/radiolab`.

## Paso 2 · Ejecutar el laboratorio en Colab

1. Abre el notebook: https://colab.research.google.com/github/JUFEVATA/radiolab/blob/main/notebooks/Clase8_RadioLab_MLOps.ipynb
2. **Archivo → Guardar una copia en Drive**, para trabajar sobre tu propia copia.
3. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → CPU → Guardar** (no hace falta GPU).
4. **Weights & Biases (opcional):** crea una cuenta gratuita en https://wandb.ai, copia tu clave en https://wandb.ai/authorize y guárdala en Colab en el panel **Secretos** (ícono de llave) con el nombre `WANDB_API_KEY`, con **Acceso al notebook** activado. Sin cuenta, cambia `MODO_WANDB = "offline"` en la celda 3.1.
5. **Entorno de ejecución → Ejecutar todo.** Las radiografías se descargan solas desde un enlace público (unos 145 MB); no necesitas tenerlas en tu Drive. En CPU todo tarda entre 5 y 8 minutos.

Al final se descarga `radiolab_models.zip` con la carpeta `models/`.

## Paso 3 · Subir tus versiones a tu fork

1. Descomprime `radiolab_models.zip`. Debe quedar una carpeta `models` con `v1`, `v2`, `v3`, `registro.json` y `contrato_inferencia.json`.
2. En tu fork: **Add file → Upload files** → arrastra la carpeta `models` completa → **Commit changes**.

## Paso 4 · Publicar la app en Streamlit Community Cloud (gratis)

1. Entra a https://share.streamlit.io con tu cuenta de GitHub y autoriza el acceso.
2. **Create app** → **Deploy a public app from GitHub**.
3. Repositorio: `TU_USUARIO/radiolab` · Rama: `main` · Archivo principal: `app.py`.
4. **Advanced settings → Python version: 3.13 → Save** (Community Cloud no lee `runtime.txt`; la versión se elige ahí).
5. **Deploy.** La primera vez tarda unos minutos porque instala TensorFlow.

Si publicas la app antes de subir `models/`, funciona solo con v1 (el `keras_model.h5` de la raíz). Al subir `models/`, la app se vuelve a publicar sola y aparece el selector con v1, v2 y v3.

Correrla en un computador (opcional): `pip install -r requirements.txt` y `streamlit run app.py`.

## Sesión 9 · El modelo como servicio en Render

En la sesión 8 el modelo vivía **dentro** de la app de Streamlit. Ahora lo separamos en dos servicios web:

```
Navegador → radiolab-web (app_cliente.py, Streamlit) → HTTP POST /predecir → radiolab-api (api.py, FastAPI + modelo) → JSON
```

**¿Por qué TFLite?** Con TensorFlow completo la API ocupa unos 700 MB de RAM y el plan gratuito de Render tiene 512 MB. El mismo modelo en `.tflite` da las mismas probabilidades y la API usa unos 50–110 MB.

### Paso 1 · Traer los archivos nuevos a tu fork
En tu fork: **Sync fork → Update branch**. Si subiste tus propias versiones en la sesión 8, ejecuta además `notebooks/Clase9_Exportar_TFLite.ipynb` y sube los `model.tflite` que genera.

### Paso 2 · Publicar la API
1. Crea una cuenta gratuita en https://render.com con tu GitHub (no pide tarjeta).
2. **New → Web Service** → elige tu fork `radiolab`.
3. Language: **Python 3** · Branch: `main` · Instance type: **Free**.
4. Build command: `pip install -r requirements-api.txt`
5. Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
6. **Deploy.** Cuando diga *Live*, abre `https://TU-API.onrender.com/docs` y prueba `POST /predecir`.

### Paso 3 · Publicar la app cliente
1. **New → Web Service** → el mismo fork, otra vez.
2. Build command: `pip install -r requirements-cliente.txt`
3. Start command: `streamlit run app_cliente.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
4. **Environment Variables:** `API_URL` = la URL de tu API (sin `/` al final).
5. **Deploy** y abre la URL de la app.

Alternativa automática: **New → Blueprint** con el `render.yaml` de este repositorio crea los dos servicios de una vez.

> En el plan gratuito, un servicio se duerme tras 15 minutos sin uso y tarda cerca de un minuto en despertar. Antes de mostrarlo, ábrelo un rato antes.

### Endpoints de la API

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/` | Bienvenida y enlaces |
| GET | `/salud` | Estado del servicio y modelos cargados |
| GET | `/versiones` | Versiones disponibles con sus métricas |
| GET | `/contrato` | Qué recibe y qué devuelve el servicio |
| POST | `/predecir` | Recibe una imagen (`archivo`) y, opcional, `?version=v2`; devuelve la predicción en JSON |
| GET | `/docs` | Documentación interactiva (Swagger) |

Probarlo en tu computador: `pip install -r requirements-api.txt`, `uvicorn api:app --reload` y abre http://127.0.0.1:8000/docs.

## Qué hace la app

| Pestaña | Qué muestra |
|---|---|
| Leer una radiografía | La clase, la confianza, las probabilidades y la respuesta JSON del servicio. Opción para leer la misma imagen con todas las versiones. |
| Comparar versiones | Exactitud, precisión, recall y F1 (con y sin las copias), hiperparámetros, recall por clase y matrices de confusión. |
| Evaluar una carpeta | Evalúa la versión elegida con una carpeta de prueba en ZIP (una subcarpeta por clase). |
| Cómo responde el servicio | Los cuatro pasos del contrato de inferencia, el orden de las clases y el `metadata.json` de la versión. |

## Contrato de inferencia

| Paso | Detalle |
|---|---|
| Entrada | Imagen PNG, JPG, JPEG, BMP o WEBP de al menos 64 px por lado |
| Preparación | RGB → recorte centrado a 224×224 (`ImageOps.fit`, LANCZOS) → píxeles a [-1, 1] (`x / 127.5 - 1`) |
| Modelo | Keras 2 `.h5` (se abre con `tf-keras`), 4 salidas en el orden de `labels.txt` |
| Salida | `clase`, `confianza`, `probabilidades`, `version`, `tiempo_ms`, `aviso` |

## Resultados de referencia

Prueba de 40 imágenes de `Prueba Data`. Las 10 de COVID-19 son copias exactas de imágenes de entrenamiento, por eso también se reporta la *prueba limpia* (30 imágenes).

| Versión | Qué es | Exactitud | F1 macro | F1 macro (limpia) |
|---|---|---|---|---|
| v1 | Teachable Machine | 75,0 % | 0,723 | 0,647 |
| v2 | Cabeza reentrenada (lr 1e-4, 10 épocas) | 72,5 % | 0,717 | 0,622 |
| v3 | Fine-tuning parcial (10 capas, lr 1e-5, 7 épocas) | 70,0 % | 0,693 | 0,591 |

Ninguna versión nueva supera a v1 por más que el ruido (una imagen = 2,5 puntos), así que v1 sigue siendo la recomendada. Con otras versiones de librerías los números pueden variar un poco.

## Dos detalles del modelo de Teachable Machine

1. **labels.txt recortado** (`Pneumo Bacte...`): la app y el notebook limpian los nombres por palabras clave sin cambiar el orden.
2. **Keras 3 no abre el `.h5`**: por eso se usa `tf-keras` en la misma versión de TensorFlow.

Datos: conjunto público de radiografías de tórax desidentificadas, usado solo con fines educativos.
