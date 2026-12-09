"""
RadioLab IA · Clasificador de radiografías de tórax (uso educativo)
-------------------------------------------------------------------
Front en Streamlit para el modelo que exporta Teachable Machine
(Exportar modelo → TensorFlow → Keras → keras_model.h5 + labels.txt).

Usa el mismo preprocesamiento que el código de ejemplo de Teachable Machine:
  1. recortar la imagen al centro y llevarla a 224 x 224 (ImageOps.fit)
  2. normalizar los píxeles al rango [-1, 1]  →  (x / 127.5) - 1

AVISO: herramienta educativa. NO sirve para diagnosticar a nadie.
"""

import io
import os
import zipfile
import unicodedata

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="RadioLab IA", page_icon="🩻", layout="wide")

TAM = (224, 224)            # tamaño de entrada de los modelos de Teachable Machine
UMBRAL_DUDA = 0.60          # por debajo de esta confianza la app avisa "resultado dudoso"
EXT_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


# --------------------------------------------------------------------------
# 1. Carga del modelo
# --------------------------------------------------------------------------
def _quitar_tildes(txt: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", txt) if unicodedata.category(c) != "Mn")


def leer_etiquetas(texto: str) -> list[str]:
    """labels.txt de Teachable Machine trae líneas como '0 COVID-19'. Quitamos el número."""
    etiquetas = []
    for linea in texto.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        partes = linea.split(" ", 1)
        etiquetas.append(partes[1].strip() if len(partes) == 2 and partes[0].isdigit() else linea)
    return etiquetas


@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_modelo(ruta_h5: str):
    """Carga keras_model.h5 exportado por Teachable Machine.

    Teachable Machine guarda el modelo con Keras 2. TensorFlow 2.16 o superior trae
    Keras 3, que no siempre lo abre. Por eso se intenta primero con `tf_keras`
    (Keras 2, se instala con `pip install tf-keras`) y, si no está, con Keras 3
    ignorando el parámetro 'groups' de DepthwiseConv2D.
    """
    try:
        import tf_keras  # Keras 2: abre los .h5 de Teachable Machine tal cual

        return tf_keras.models.load_model(ruta_h5, compile=False)
    except ImportError:
        pass

    import tensorflow as tf

    class DepthwiseConv2DCompat(tf.keras.layers.DepthwiseConv2D):
        def __init__(self, *args, groups=None, **kwargs):  # noqa: ARG002 (se ignora a propósito)
            super().__init__(*args, **kwargs)

    return tf.keras.models.load_model(
        ruta_h5, compile=False, custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompat}
    )


def guardar_subida(archivo, nombre: str) -> str:
    """Guarda un archivo subido en una carpeta temporal y devuelve su ruta."""
    carpeta = os.path.join(os.path.expanduser("~"), ".radiolab")
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, nombre)
    with open(ruta, "wb") as f:
        f.write(archivo.getbuffer())
    return ruta


# --------------------------------------------------------------------------
# 2. Preprocesamiento y predicción (igual que el snippet de Teachable Machine)
# --------------------------------------------------------------------------
def preparar(imagen: Image.Image) -> np.ndarray:
    imagen = imagen.convert("RGB")
    imagen = ImageOps.fit(imagen, TAM, Image.Resampling.LANCZOS)
    arreglo = np.asarray(imagen).astype(np.float32)
    normalizado = (arreglo / 127.5) - 1
    return normalizado[np.newaxis, ...]          # forma (1, 224, 224, 3)


def predecir(modelo, imagenes: list[Image.Image]) -> np.ndarray:
    lote = np.concatenate([preparar(im) for im in imagenes], axis=0)
    return modelo.predict(lote, verbose=0)


# --------------------------------------------------------------------------
# 3. Interfaz
# --------------------------------------------------------------------------
st.title("🩻 RadioLab IA")
st.caption("Clasificador de radiografías de tórax entrenado en Teachable Machine · **uso educativo**")
st.warning(
    "Esta app es un ejercicio de clase. **No es un dispositivo médico** y sus resultados no son un "
    "diagnóstico. Una radiografía la interpreta siempre un profesional de la salud.",
    icon="⚠️",
)

with st.sidebar:
    st.header("1 · Tu modelo")
    st.write(
        "En Teachable Machine: **Exportar modelo → TensorFlow → Keras → Descargar mi modelo**. "
        "Descomprime el .zip y sube aquí los dos archivos."
    )
    h5_subido = st.file_uploader("keras_model.h5", type=["h5"])
    labels_subido = st.file_uploader("labels.txt", type=["txt"])

    modelo, etiquetas = None, None
    if h5_subido and labels_subido:
        modelo = cargar_modelo(guardar_subida(h5_subido, "keras_model.h5"))
        etiquetas = leer_etiquetas(labels_subido.getvalue().decode("utf-8"))
    elif os.path.exists("keras_model.h5") and os.path.exists("labels.txt"):
        # Si los archivos están junto a app.py (por ejemplo en GitHub), se usan directamente.
        modelo = cargar_modelo("keras_model.h5")
        with open("labels.txt", encoding="utf-8") as f:
            etiquetas = leer_etiquetas(f.read())
        st.info("Usando keras_model.h5 y labels.txt de la carpeta de la app.")

    if modelo is not None:
        n_salidas = int(modelo.output_shape[-1])
        if n_salidas != len(etiquetas):
            st.error(f"El modelo tiene {n_salidas} salidas pero labels.txt trae {len(etiquetas)} clases.")
            modelo = None
        else:
            st.success(f"Modelo listo · {n_salidas} clases")
            if any(e.endswith("...") for e in etiquetas):
                st.warning("Teachable Machine recortó algunos nombres en labels.txt (terminan en «...»). "
                           "Puedes corregirlos abriendo labels.txt con un editor de texto.")
            for i, e in enumerate(etiquetas):
                st.write(f"`{i}` {e}")

if modelo is None:
    st.info("👈 Sube **keras_model.h5** y **labels.txt** en la barra lateral para empezar.")
    st.stop()

tab_una, tab_eval = st.tabs(["🔍 Probar imágenes", "📊 Evaluar con carpeta de prueba"])

# ---- Pestaña 1: una o varias imágenes ------------------------------------
with tab_una:
    archivos = st.file_uploader(
        "Sube una o varias radiografías", type=[e[1:] for e in EXT_IMG], accept_multiple_files=True
    )
    if archivos:
        imagenes = [Image.open(a) for a in archivos]
        probs = predecir(modelo, imagenes)
        for archivo, imagen, p in zip(archivos, imagenes, probs):
            idx = int(np.argmax(p))
            conf = float(p[idx])
            col_img, col_res = st.columns([1, 2])
            with col_img:
                st.image(imagen, caption=archivo.name, use_container_width=True)
            with col_res:
                st.subheader(f"Predicción: {etiquetas[idx]}")
                st.metric("Confianza", f"{conf:.0%}")
                if conf < UMBRAL_DUDA:
                    st.warning("Resultado dudoso: el modelo no está seguro. Revisa la imagen y el entrenamiento.")
                tabla = pd.DataFrame({"Clase": etiquetas, "Probabilidad": p}).sort_values(
                    "Probabilidad", ascending=False
                )
                st.bar_chart(tabla, x="Clase", y="Probabilidad", horizontal=True)
            st.divider()

# ---- Pestaña 2: evaluar con un .zip organizado por carpetas ----------------
with tab_eval:
    st.write(
        "Sube un **.zip** con una subcarpeta por clase (por ejemplo `Prueba Data/COVID-19/…`). "
        "La app predice cada imagen y calcula la exactitud y la matriz de confusión."
    )
    zip_subido = st.file_uploader("Carpeta de prueba comprimida (.zip)", type=["zip"])
    if zip_subido:
        with zipfile.ZipFile(io.BytesIO(zip_subido.getvalue())) as zf:
            nombres = [
                n for n in zf.namelist()
                if n.lower().endswith(EXT_IMG) and not n.startswith("__MACOSX") and "/" in n
            ]
            carpetas = sorted({n.rstrip("/").split("/")[-2] for n in nombres})

            # Emparejar cada carpeta con una clase del modelo (se puede corregir a mano)
            claves = {
                "covid": "covid", "saludable": "salud", "healthy": "salud", "normal": "salud",
                "viral": "vir", "bacterial": "bac", "bacteriana": "bac",
            }

            def sugerir(carpeta: str) -> int:
                c = _quitar_tildes(carpeta).lower()
                for i, e in enumerate(etiquetas):
                    if _quitar_tildes(e).lower() == c:
                        return i
                for palabra, raiz in claves.items():
                    if palabra in c:
                        for i, e in enumerate(etiquetas):
                            if raiz in _quitar_tildes(e).lower():
                                return i
                return 0

            st.write("**¿A qué clase corresponde cada carpeta?**")
            mapa = {}
            cols = st.columns(max(1, len(carpetas)))
            for col, carpeta in zip(cols, carpetas):
                mapa[carpeta] = col.selectbox(carpeta, range(len(etiquetas)), index=sugerir(carpeta),
                                              format_func=lambda i: etiquetas[i], key=f"map_{carpeta}")

            if st.button("Evaluar", type="primary"):
                reales, predichas, confs, archivos_ev = [], [], [], []
                barra = st.progress(0.0)
                for k, n in enumerate(nombres):
                    img = Image.open(io.BytesIO(zf.read(n)))
                    p = predecir(modelo, [img])[0]
                    reales.append(mapa[n.rstrip("/").split("/")[-2]])
                    predichas.append(int(np.argmax(p)))
                    confs.append(float(np.max(p)))
                    archivos_ev.append(n.split("/")[-1])
                    barra.progress((k + 1) / len(nombres))

                reales, predichas = np.array(reales), np.array(predichas)
                exactitud = float((reales == predichas).mean())
                c1, c2 = st.columns(2)
                c1.metric("Exactitud en prueba", f"{exactitud:.0%}")
                c2.metric("Imágenes evaluadas", len(nombres))

                k = len(etiquetas)
                matriz = np.zeros((k, k), dtype=int)
                for r, p in zip(reales, predichas):
                    matriz[r, p] += 1
                st.write("**Matriz de confusión** (filas = clase real, columnas = predicción)")
                st.dataframe(pd.DataFrame(matriz, index=etiquetas, columns=etiquetas), use_container_width=True)

                por_clase = pd.DataFrame({
                    "Clase": etiquetas,
                    "Aciertos": [int(matriz[i, i]) for i in range(k)],
                    "Total": [int(matriz[i].sum()) for i in range(k)],
                })
                por_clase["Exactitud"] = (por_clase["Aciertos"] / por_clase["Total"].replace(0, np.nan)).map(
                    lambda v: "—" if pd.isna(v) else f"{v:.0%}")
                st.write("**Exactitud por clase**")
                st.dataframe(por_clase, hide_index=True, use_container_width=True)

                errores = pd.DataFrame({
                    "Archivo": archivos_ev,
                    "Real": [etiquetas[i] for i in reales],
                    "Predicción": [etiquetas[i] for i in predichas],
                    "Confianza": [f"{c:.0%}" for c in confs],
                })[reales != predichas]
                with st.expander(f"Ver imágenes mal clasificadas ({len(errores)})"):
                    st.dataframe(errores, hide_index=True, use_container_width=True)
