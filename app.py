"""
RadioLab IA · MLOps Lab (Clase 8)
---------------------------------
App de Streamlit para consumir y comparar las versiones del clasificador de radiografías de tórax
(V1 de Teachable Machine; V2 y V3 reentrenadas en Colab).

Estructura que espera (la genera el notebook Clase8_RadioLab_MLOps.ipynb):
    models/registro.json
    models/v1/keras_model.h5 · labels.txt · metadata.json
    models/v2/...  models/v3/...

AVISO: prototipo educativo. NO es un dispositivo médico ni sirve para diagnosticar.
"""

import io
import json
import os
import zipfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import radiolab_core as rc

st.set_page_config(page_title="RadioLab IA · MLOps", page_icon="🩻", layout="wide")

UMBRAL_DUDA = 0.60
NARANJA, MAGENTA, GRIS = "#FF7C1A", "#CB318E", "#B8BDC7"

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
.tarjeta {border: 1px solid #E5E7EB; border-radius: 12px; padding: 0.9rem 1rem; background: #FAFAFB;}
.etiqueta {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
           background: #FFF1E6; color: #B4520A; margin-right: 6px;}
.etiqueta.rec {background: #E8F5D6; color: #3F6B00;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- carga
@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo_en_cache(ruta_h5: str, _firma: float):
    return rc.cargar_modelo(ruta_h5)


def cargar_version(info: dict):
    ruta = info["ruta"]
    h5 = os.path.join(ruta, "keras_model.h5")
    modelo = modelo_en_cache(h5, os.path.getmtime(h5))
    with open(os.path.join(ruta, "labels.txt"), encoding="utf-8") as f:
        etiquetas = rc.leer_etiquetas(f.read())
    if int(modelo.output_shape[-1]) != len(etiquetas):
        st.error(f"El modelo tiene {modelo.output_shape[-1]} salidas pero labels.txt trae {len(etiquetas)} clases.")
        st.stop()
    return modelo, etiquetas


def guardar_subida(archivo, nombre):
    carpeta = os.path.join(os.path.expanduser("~"), ".radiolab", "propio")
    os.makedirs(carpeta, exist_ok=True)
    with open(os.path.join(carpeta, nombre), "wb") as f:
        f.write(archivo.getbuffer())
    return carpeta


def metricas_de(info: dict, particion: str = "prueba") -> dict:
    return (info.get("metricas") or {}).get(particion) or {}


def fmt(v, pct=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.0%}" if pct else f"{v:,}"


# ----------------------------------------------------------------------------- registro
REGISTRO = rc.descubrir_versiones(os.path.dirname(os.path.abspath(__file__)))
VERSIONES = REGISTRO["versiones"]

st.title("🩻 RadioLab IA · MLOps Lab")
st.caption("Clasificador de radiografías de tórax con versiones, métricas y servicio de inferencia · **uso educativo**")
st.warning("**Prototipo educativo.** No es un dispositivo médico y sus resultados **no son un diagnóstico**. "
           "Usa solo imágenes públicas y desidentificadas. Una radiografía la interpreta siempre un profesional de la salud.",
           icon="⚠️")

# ----------------------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Versión del modelo")
    opciones = list(VERSIONES)
    with st.expander("Usar mi propio modelo de Teachable Machine"):
        h5_subido = st.file_uploader("keras_model.h5", type=["h5"])
        labels_subido = st.file_uploader("labels.txt", type=["txt"])
        if h5_subido and labels_subido:
            carpeta = guardar_subida(h5_subido, "keras_model.h5")
            guardar_subida(labels_subido, "labels.txt")
            VERSIONES["propio"] = {"version": "propio", "descripcion": "Modelo subido por ti", "ruta": carpeta}
            opciones.append("propio")
    if not opciones:
        st.error("No encontré modelos. Agrega la carpeta `models/` o sube tu modelo.")
        st.stop()

    rec = REGISTRO["recomendada"]

    def etiqueta_opcion(v):
        d = VERSIONES[v].get("descripcion", "")
        return f"{v} · {d}" + ("  ⭐" if v == rec else "")

    version = st.radio("Elige la versión", opciones, index=opciones.index(rec) if rec in opciones else 0,
                       format_func=etiqueta_opcion, label_visibility="collapsed")
    info = VERSIONES[version]
    modelo, etiquetas = cargar_version(info)

    st.markdown(
        f"<span class='etiqueta'>{version}</span>"
        + ("<span class='etiqueta rec'>recomendada</span>" if version == rec else ""),
        unsafe_allow_html=True)
    m = metricas_de(info)
    c1, c2 = st.columns(2)
    c1.metric("Exactitud (prueba)", fmt(m.get("accuracy")))
    c2.metric("F1 macro (prueba)", fmt(m.get("f1_macro")))
    st.markdown(f"**Padre:** {info.get('padre') or '—'}  \n**Fecha:** {str(info.get('fecha', '—'))[:16].replace('T', ' ')}  \n"
                f"**Parámetros entrenables:** {fmt(info.get('parametros_entrenables'), pct=False)}")
    hp = info.get("hiperparametros")
    if hp:
        with st.expander("Hiperparámetros"):
            st.dataframe(pd.DataFrame({"valor": {k: str(v) for k, v in hp.items()}}), use_container_width=True)
    st.divider()
    st.caption("Las métricas vienen de `models/registro.json`, generado en el notebook de la clase 8 "
               "con la misma prueba para todas las versiones.")

# ----------------------------------------------------------------------------- pestañas
tab_pred, tab_comp, tab_eval, tab_contrato = st.tabs(
    ["🔍 Predecir", "📊 Comparar versiones", "🧪 Evaluar con ZIP", "📄 Contrato y metadatos"])


def grafico_probabilidades(probabilidades: dict, clase: str):
    df = pd.DataFrame({"Clase": list(probabilidades), "Probabilidad": list(probabilidades.values())})
    df["predicha"] = df["Clase"] == clase
    barras = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("Clase:N", sort="-x", title=None),
        color=alt.condition("datum.predicha", alt.value(NARANJA), alt.value(GRIS)),
        tooltip=["Clase", alt.Tooltip("Probabilidad:Q", format=".1%")])
    texto = barras.mark_text(align="left", dx=4).encode(text=alt.Text("Probabilidad:Q", format=".0%"), color=alt.value("#333"))
    return (barras + texto).properties(height=170)


# ---- 1 · Predecir --------------------------------------------------------------
with tab_pred:
    st.subheader(f"Predicción con la versión {version}")
    archivos = st.file_uploader("Sube una o varias radiografías", type=[e[1:] for e in rc.EXTENSIONES],
                                accept_multiple_files=True)
    comparar = st.toggle("Comparar esta imagen con todas las versiones", value=False,
                         help="Ejecuta la misma imagen en cada versión registrada.")
    for archivo in archivos or []:
        imagen = Image.open(archivo)
        try:
            r = rc.inferir(modelo, etiquetas, imagen, version)
        except ValueError as e:
            st.error(f"{archivo.name}: {e}")
            continue
        col_img, col_res = st.columns([1, 2], gap="large")
        with col_img:
            st.image(imagen, caption=archivo.name, use_container_width=True)
        with col_res:
            a, b, c = st.columns(3)
            a.metric("Predicción", r["clase"])
            b.metric("Confianza", f"{r['confianza']:.0%}")
            c.metric("Tiempo", f"{r['tiempo_ms']:.0f} ms")
            if r["confianza"] < UMBRAL_DUDA:
                st.warning("Resultado dudoso: la confianza es menor a 60 %.")
            st.altair_chart(grafico_probabilidades(r["probabilidades"], r["clase"]), use_container_width=True)
            with st.expander("Respuesta del servicio (JSON)"):
                st.json({**r, "confianza": round(r["confianza"], 4),
                         "probabilidades": {k: round(v, 4) for k, v in r["probabilidades"].items()}})
        if comparar:
            filas = []
            for v, inf in VERSIONES.items():
                mv, ev = cargar_version(inf)
                rv = rc.inferir(mv, ev, imagen, v)
                filas.append({"versión": v, "predicción": rv["clase"], "confianza": rv["confianza"],
                              **{e: rv["probabilidades"][e] for e in ev}})
            st.dataframe(pd.DataFrame(filas).set_index("versión").style.format(
                {c: "{:.0%}" for c in ["confianza", *etiquetas]}), use_container_width=True)
        st.divider()
    if not archivos:
        st.info("Sube una radiografía para ver la predicción, la confianza y las probabilidades de las cuatro clases.")

# ---- 2 · Comparar versiones ----------------------------------------------------
with tab_comp:
    st.subheader("Comparación de versiones (misma prueba para todas)")
    con_metricas = {v: i for v, i in VERSIONES.items() if i.get("metricas")}
    if not con_metricas:
        st.info("Aún no hay métricas registradas. Ejecuta el notebook de la clase 8 y sube la carpeta `models/`.")
    else:
        prueba = REGISTRO.get("prueba") or {}
        if prueba.get("contaminadas"):
            st.info(f"La prueba tiene {prueba['n']} imágenes; {prueba['contaminadas']} son copias de imágenes de entrenamiento. "
                    "Por eso se reporta también la **prueba limpia** (sin esas imágenes).")
        filas = []
        for v, i in con_metricas.items():
            p, l = metricas_de(i, "prueba"), metricas_de(i, "prueba_limpia")
            hp = i.get("hiperparametros") or {}
            filas.append({"versión": v, "padre": i.get("padre") or "—",
                          "exactitud": p.get("accuracy"), "precisión": p.get("precision_macro"),
                          "recall": p.get("recall_macro"), "F1 macro": p.get("f1_macro"),
                          "F1 macro (limpia)": l.get("f1_macro"),
                          "tiempo (s)": f"{i['tiempo_entrenamiento_s']:.0f}" if i.get("tiempo_entrenamiento_s") else "—",
                          "param. entrenables": fmt(i.get("parametros_entrenables"), pct=False),
                          "lr": str(hp.get("tasa_aprendizaje", "—")), "épocas": str(hp.get("epocas_reales", hp.get("epocas", "—"))),
                          "lote": str(hp.get("tamano_lote", "—")), "capas base": str(hp.get("capas_base_entrenables", "—"))})
        tabla = pd.DataFrame(filas).set_index("versión")
        st.dataframe(tabla.style.format({c: "{:.1%}" for c in ["exactitud", "precisión", "recall", "F1 macro", "F1 macro (limpia)"]},
                                        na_rep="—"),
                     use_container_width=True)
        st.caption(f"⭐ Recomendada: **{rec}**. Regla: una versión nueva reemplaza a la actual solo si la supera por más "
                   "que el ruido (más de una imagen) sin empeorar ninguna enfermedad.")

        largo = tabla[["exactitud", "precisión", "recall", "F1 macro", "F1 macro (limpia)"]].reset_index().melt(
            "versión", var_name="métrica", value_name="valor")
        st.altair_chart(alt.Chart(largo).mark_bar().encode(
            x=alt.X("métrica:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)), xOffset="versión:N",
            y=alt.Y("valor:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.Color("versión:N", scale=alt.Scale(range=[GRIS, NARANJA, MAGENTA, "#7FC200"])),
            tooltip=["versión", "métrica", alt.Tooltip("valor:Q", format=".1%")]).properties(height=280),
            use_container_width=True)

        st.markdown("**Recall por clase** (de los casos reales de cada clase, ¿cuántos encontró?)")
        rc_filas = [{"versión": v, "clase": c, "recall": d["recall"]}
                    for v, i in con_metricas.items() for c, d in (i.get("por_clase") or {}).items()]
        if rc_filas:
            st.altair_chart(alt.Chart(pd.DataFrame(rc_filas)).mark_bar().encode(
                x=alt.X("clase:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="versión:N",
                y=alt.Y("recall:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("versión:N", scale=alt.Scale(range=[GRIS, NARANJA, MAGENTA, "#7FC200"])),
                tooltip=["versión", "clase", alt.Tooltip("recall:Q", format=".0%")]).properties(height=250),
                use_container_width=True)

        st.markdown("**Matrices de confusión en prueba** (filas = clase real, columnas = predicción)")
        cols = st.columns(len(con_metricas))
        for col, (v, i) in zip(cols, con_metricas.items()):
            matriz = i.get("matriz_prueba")
            if not matriz:
                continue
            nombres = [c.replace("Neumonía ", "N. ") for c in (i.get("clases") or etiquetas)]
            df = pd.DataFrame([{"real": nombres[a], "predicción": nombres[b], "n": matriz[a][b]}
                               for a in range(len(matriz)) for b in range(len(matriz))])
            base = alt.Chart(df).encode(x=alt.X("predicción:N", sort=nombres), y=alt.Y("real:N", sort=nombres))
            with col:
                st.markdown(f"**{v}**")
                st.altair_chart((base.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(scheme="oranges"), legend=None))
                                 + base.mark_text(fontSize=14).encode(text="n:Q")).properties(height=240),
                                use_container_width=True)

# ---- 3 · Evaluar con ZIP --------------------------------------------------------
with tab_eval:
    st.subheader(f"Evaluar la versión {version} con una carpeta de prueba")
    st.write("Sube un **.zip** con una subcarpeta por clase (por ejemplo `Prueba Data/covid-19/…`). "
             "La app predice cada imagen y calcula exactitud, precisión, recall, F1 y la matriz de confusión.")
    zip_subido = st.file_uploader("Carpeta de prueba comprimida (.zip)", type=["zip"])
    if zip_subido:
        with zipfile.ZipFile(io.BytesIO(zip_subido.getvalue())) as zf:
            nombres = [n for n in zf.namelist()
                       if n.lower().endswith(rc.EXTENSIONES) and not n.startswith("__MACOSX") and "/" in n]
            carpetas = sorted({n.rstrip("/").split("/")[-2] for n in nombres})

            def sugerir(carpeta):
                limpio = rc.nombre_limpio(carpeta)
                return etiquetas.index(limpio) if limpio in etiquetas else 0

            st.write("**¿A qué clase corresponde cada carpeta?**")
            mapa = {}
            for col, carpeta in zip(st.columns(max(1, len(carpetas))), carpetas):
                mapa[carpeta] = col.selectbox(carpeta, range(len(etiquetas)), index=sugerir(carpeta),
                                              format_func=lambda i: etiquetas[i], key=f"map_{carpeta}")
            if st.button("Evaluar", type="primary"):
                reales, predichas, confs, archivos_ev = [], [], [], []
                barra = st.progress(0.0)
                for k, n in enumerate(nombres):
                    p = rc.predecir_lote(modelo, [zf.read(n)])[0]
                    reales.append(mapa[n.rstrip("/").split("/")[-2]])
                    predichas.append(int(np.argmax(p)))
                    confs.append(float(np.max(p)))
                    archivos_ev.append(n.split("/")[-1])
                    barra.progress((k + 1) / len(nombres))
                reales, predichas = np.array(reales), np.array(predichas)
                K = len(etiquetas)
                matriz = np.zeros((K, K), dtype=int)
                for a, b in zip(reales, predichas):
                    matriz[a, b] += 1
                tp = np.diag(matriz).astype(float)
                prec = np.divide(tp, matriz.sum(0), out=np.zeros(K), where=matriz.sum(0) > 0)
                rec_ = np.divide(tp, matriz.sum(1), out=np.zeros(K), where=matriz.sum(1) > 0)
                f1 = np.divide(2 * prec * rec_, prec + rec_, out=np.zeros(K), where=(prec + rec_) > 0)
                presentes = matriz.sum(1) > 0
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Exactitud", f"{(reales == predichas).mean():.0%}")
                c2.metric("Precisión macro", f"{prec[presentes].mean():.0%}")
                c3.metric("Recall macro", f"{rec_[presentes].mean():.0%}")
                c4.metric("F1 macro", f"{f1[presentes].mean():.0%}")
                st.dataframe(pd.DataFrame(matriz, index=etiquetas, columns=etiquetas), use_container_width=True)
                st.dataframe(pd.DataFrame({"precisión": prec, "recall": rec_, "F1": f1, "n": matriz.sum(1)}, index=etiquetas)
                             .style.format({"precisión": "{:.0%}", "recall": "{:.0%}", "F1": "{:.0%}"}),
                             use_container_width=True)
                errores = pd.DataFrame({"Archivo": archivos_ev, "Real": [etiquetas[i] for i in reales],
                                        "Predicción": [etiquetas[i] for i in predichas],
                                        "Confianza": [f"{c:.0%}" for c in confs]})[reales != predichas]
                with st.expander(f"Imágenes mal clasificadas ({len(errores)})"):
                    st.dataframe(errores, hide_index=True, use_container_width=True)

# ---- 4 · Contrato y metadatos ---------------------------------------------------
with tab_contrato:
    st.subheader("Contrato de inferencia")
    st.write("Cualquier cliente (esta app, una API o un script) debe respetar el mismo contrato: "
             "**entrada → procesamiento → modelo → salida**.")
    a, b, c, d = st.columns(4)
    a.markdown("<div class='tarjeta'><b>1 · Entrada</b><br>Imagen PNG, JPG, BMP o WEBP de al menos 64 px por lado.</div>", unsafe_allow_html=True)
    b.markdown("<div class='tarjeta'><b>2 · Procesamiento</b><br>RGB · recorte centrado 224×224 · píxeles a [-1, 1].</div>", unsafe_allow_html=True)
    c.markdown(f"<div class='tarjeta'><b>3 · Modelo</b><br>{version} · Keras 2 .h5 · {len(etiquetas)} salidas softmax.</div>", unsafe_allow_html=True)
    d.markdown("<div class='tarjeta'><b>4 · Salida</b><br>Clase, confianza, 4 probabilidades y versión usada.</div>", unsafe_allow_html=True)
    st.markdown("")
    contrato = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "contrato_inferencia.json")
    izq, der = st.columns(2)
    with izq:
        st.markdown("**contrato_inferencia.json**")
        if os.path.exists(contrato):
            st.json(json.load(open(contrato, encoding="utf-8")), expanded=False)
        st.markdown("**Orden de etiquetas de esta versión**")
        st.dataframe(pd.DataFrame({"salida": range(len(etiquetas)), "clase": etiquetas}), hide_index=True)
    with der:
        st.markdown(f"**metadata.json · {version}**")
        meta = os.path.join(info["ruta"], "metadata.json")
        if os.path.exists(meta):
            st.json(json.load(open(meta, encoding="utf-8")), expanded=False)
        else:
            st.caption("Esta versión no tiene metadata.json.")
    st.markdown("""
| | Qué es | Aquí |
|---|---|---|
| **Entrenamiento** | Ajustar los pesos con datos etiquetados | Teachable Machine (V1) y Colab (V2, V3) |
| **Inferencia** | Usar el modelo ya entrenado con datos nuevos | `radiolab_core.inferir()` |
| **Interfaz gráfica** | Pantalla para que una persona use el modelo | Esta app de Streamlit |
| **API** | Acceso por HTTP para que otro programa use el modelo | FastAPI en el notebook |
""")
