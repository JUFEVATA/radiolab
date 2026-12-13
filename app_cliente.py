"""
app_cliente.py · RadioLab cliente (sesión 9)
--------------------------------------------
Una app de Streamlit que NO carga el modelo: le envía la radiografía a la API (api.py)
por HTTP y muestra lo que la API responde. Es la arquitectura "frontend + servicio":

    Navegador → app_cliente.py (Streamlit) → HTTP POST /predecir → api.py (FastAPI + modelo) → JSON

Variable de entorno (Render → Environment)
  API_URL   dirección de tu API, por ejemplo https://radiolab-api-xxxx.onrender.com  (sin "/" al final)

Prototipo educativo: NO es un dispositivo médico ni un diagnóstico.
"""

import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="RadioLab · cliente", page_icon="static/favicon.png", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
ESPERA = 90  # segundos. En el plan gratuito, una API dormida tarda hasta ~1 minuto en despertar.

TINTA, PELICULA, LAPIZ, ACERO, LADRILLO = "#1E2A35", "#142230", "#D9A21B", "#A9B7C4", "#B4432E"
UMBRAL_DUDA = 0.60

st.markdown(f"""
<style>
.block-container {{max-width: 1180px; padding-top: 2.2rem;}}
.cabecera h1 {{font-size: 2.6rem; font-weight: 700; margin: 0 0 .25rem 0; padding: 0;}}
.cabecera p {{font-size: 1.05rem; max-width: 64ch; color: #3E4C59; margin: 0;}}
.cabecera p strong {{color: {TINTA};}}
[class*="st-key-visor"] {{background: {PELICULA}; border-radius: 6px; padding: 1.1rem; display: flex; justify-content: center;}}
[class*="st-key-visor"] [data-testid="stCaptionContainer"] {{color: #9FB0C0;}}
[data-testid="stMarkdownContainer"] p.lectura-version {{color: #5B6876; margin: 0;}}
[data-testid="stMarkdownContainer"] p.lectura-clase {{font-size: 2.4rem; font-weight: 700; line-height: 1.1; margin: .15rem 0 .5rem 0;
    border-bottom: 4px solid {LAPIZ}; display: inline-block; padding-bottom: .1rem;}}
[data-testid="stMarkdownContainer"] p.lectura-dato {{margin: 0 0 .2rem 0;}}
[data-testid="stMarkdownContainer"] p.duda {{color: {LADRILLO}; font-weight: 700;}}
[data-testid="stMarkdownContainer"] p.url-api {{font-family: ui-monospace, Menlo, monospace; font-size: .85rem; word-break: break-all;
    background: #FFFFFF; border: 1px solid #D5DCE2; border-radius: 4px; padding: .5rem .7rem; margin: 0;}}
.flujo {{font-family: ui-monospace, Menlo, monospace; font-size: .85rem; background: #F0F3F5; border-radius: 4px;
    padding: .6rem .8rem; color: #3E4C59; line-height: 1.6;}}
</style>
""", unsafe_allow_html=True)


def pct(v):
    return f"{v * 100:.0f} %".replace(".", ",")


@st.cache_data(ttl=60, show_spinner=False)
def consultar(ruta: str):
    """GET a la API. Devuelve (datos, error)."""
    try:
        r = requests.get(f"{API_URL}{ruta}", timeout=ESPERA)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.RequestException as e:
        return None, str(e)


def grafico(probabilidades: dict, clase: str):
    df = pd.DataFrame({"Clase": list(probabilidades), "p": list(probabilidades.values())})
    df["texto"] = df["p"].map(pct)
    df["leida"] = df["Clase"] == clase
    base = alt.Chart(df).encode(y=alt.Y("Clase:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False)))
    barras = base.mark_bar(height=14).encode(x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=None),
                                             color=alt.condition("datum.leida", alt.value(LAPIZ), alt.value(ACERO)))
    texto = base.mark_text(align="left", dx=6, fontSize=13, color=TINTA).encode(x="p:Q", text="texto:N")
    return (barras + texto).properties(height=150).configure_view(stroke=None).configure_axis(
        labelFontSize=13, labelColor=TINTA)


# --------------------------------------------------------------------------- cabecera
st.markdown("""
<div class="cabecera">
  <h1>RadioLab · cliente</h1>
  <p>Esta app no tiene el modelo: envía tu radiografía a un <strong>servicio de inferencia</strong> en internet
  y muestra lo que responde. <strong>Es un ejercicio de clase: no sirve para diagnosticar a nadie.</strong></p>
</div>
""", unsafe_allow_html=True)
st.write("")

# --------------------------------------------------------------------------- barra lateral: estado de la API
with st.sidebar:
    st.subheader("Servicio de inferencia")
    st.markdown(f'<p class="url-api">{API_URL}</p>', unsafe_allow_html=True)
    with st.spinner("Conectando con la API… si estaba dormida puede tardar hasta un minuto."):
        salud, error = consultar("/salud")
    if error:
        st.error("No hay conexión con la API.")
        st.caption(f"Detalle: {error}")
        st.markdown("Revisa que la variable de entorno **API_URL** tenga la dirección de tu API "
                    "y que el servicio esté activo en Render.")
        if st.button("Reintentar"):
            st.cache_data.clear()
            st.rerun()
        st.stop()
    st.success("API conectada")
    datos_versiones, _ = consultar("/versiones")
    opciones = [v["version"] for v in (datos_versiones or {}).get("versiones", [])] or ["v1"]
    por_defecto = (datos_versiones or {}).get("por_defecto") or opciones[0]
    version = st.radio("Versión del modelo", opciones, index=opciones.index(por_defecto) if por_defecto in opciones else 0,
                       format_func=lambda v: f"{v} (por defecto)" if v == por_defecto else v)
    st.markdown(f"[Abrir la documentación de la API]({API_URL}/docs)")
    st.markdown(f'<div class="flujo">Tú → esta app<br>→ POST {API_URL.split("//")[-1]}/predecir<br>'
                f'→ modelo {version}<br>→ JSON → esta app</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- lectura
archivo = st.file_uploader("Radiografía de tórax (PNG o JPG)", type=["png", "jpg", "jpeg", "bmp", "webp"])
if archivo is None:
    st.info("Sube una radiografía para enviarla a la API.")
    st.stop()

izq, der = st.columns([5, 4], gap="large")
with izq:
    with st.container(key="visor"):
        st.image(archivo, caption=archivo.name, width="stretch")

with der:
    t0 = time.perf_counter()
    with st.spinner("Enviando la imagen a la API…"):
        try:
            respuesta = requests.post(f"{API_URL}/predecir", params={"version": version},
                                      files={"archivo": (archivo.name, archivo.getvalue(), archivo.type)},
                                      timeout=ESPERA)
        except requests.exceptions.Timeout:
            st.error(f"La API no respondió en {ESPERA} segundos. Intenta de nuevo: quizá se estaba despertando.")
            st.stop()
        except requests.exceptions.RequestException as e:
            st.error(f"No se pudo hablar con la API: {e}")
            st.stop()
    ida_y_vuelta = (time.perf_counter() - t0) * 1000

    if respuesta.status_code != 200:
        detalle = respuesta.json().get("detail") if "json" in respuesta.headers.get("content-type", "") else respuesta.text
        st.error(f"La API respondió con el código {respuesta.status_code}: {detalle}")
        st.stop()

    r = respuesta.json()
    st.markdown(f'<p class="lectura-version">La API leyó con la versión {r["version"]}</p>'
                f'<p class="lectura-clase">{r["clase"]}</p>'
                f'<p class="lectura-dato">Confianza: {pct(r["confianza"])}</p>', unsafe_allow_html=True)
    if r["confianza"] < UMBRAL_DUDA:
        st.markdown(f'<p class="duda">Confianza menor a {pct(UMBRAL_DUDA)}: el modelo duda.</p>', unsafe_allow_html=True)
    st.altair_chart(grafico(r["probabilidades"], r["clase"]), theme=None, width="stretch")

    c1, c2, c3 = st.columns(3)
    c1.metric("Código HTTP", respuesta.status_code)
    c2.metric("Modelo", f"{r['tiempo_ms']:.0f} ms")
    c3.metric("Ida y vuelta", f"{ida_y_vuelta:.0f} ms", help="Lo que tardó todo: subir la imagen por internet, "
              "que la API la lea y que vuelva la respuesta. La diferencia con el tiempo del modelo es la red.")
    with st.expander("Respuesta de la API en JSON"):
        st.json(r)
