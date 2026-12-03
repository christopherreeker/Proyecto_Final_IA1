"""
Antes de hacer clic — detector de riesgo de phishing en URLs

Inteligencia Artificial I | Dr. Eduardo Emmanuel Rodríguez López
Christopher Brandon Reeker Cireno (#610220)
Ruth Elizabeth Soriano Barrera (#637044)
Jueves 3 de diciembre de 2026

Firma de Honor UDEM: Damos nuestra palabra que hemos realizado esta actividad
con integridad académica.

Datos: Hannousse, A. y Yahiouche, S. (2021). Web page phishing detection,
versión 3. Mendeley Data. https://doi.org/10.17632/c2gw7fy2j4.3 (CC BY 4.0).
dataset_phishing.csv debe estar en la misma carpeta que este script.

Si no hay entorno virtual:
python3 -m venv .venv
source .venv/bin/activate          (Mac/Linux)
.venv\\Scripts\\activate           (Windows)

Luego:
pip install streamlit pandas numpy scikit-learn matplotlib seaborn
streamlit run Soriano_Reeker_PF.py
"""

import re
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Antes de hacer clic",
    layout="wide",
    initial_sidebar_state="expanded",
)

RUTA_DATOS = Path(__file__).parent / "dataset_phishing.csv"

PALABRAS_SOSPECHOSAS = ["login", "signin", "verify", "secure", "account",
                        "update", "confirm", "password", "bank", "webscr"]
ACORTADORES = ["bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd",
               "buff.ly", "cutt.ly", "rebrand.ly", "shorturl.at"]
SEGUNDO_NIVEL_PAIS = ["com", "co", "net", "org", "gob", "gov", "edu", "ac"]

VARIABLES_NUMERICAS = [
    "largo_url", "largo_host", "largo_ruta", "num_puntos", "num_guiones",
    "num_diagonales", "num_parametros", "proporcion_digitos", "num_subdominios",
    "usa_https", "usa_ip", "tiene_arroba", "tiene_puerto", "tiene_punycode",
    "tiene_www", "solo_pagina_principal", "http_en_ruta", "acortador",
    "palabras_sospechosas",
]
VARIABLES_CATEGORICAS = ["tld"]
VARIABLES_SIN_WWW = [v for v in VARIABLES_NUMERICAS if v != "tiene_www"]

RIESGO_MEDIO = 0.3
RIESGO_ALTO = 0.7


def es_ip(host):
    return re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host) is not None


def separar_url(url):
    try:
        partes = urlsplit(url)
        host = partes.hostname or ""
        puerto = partes.port
    except ValueError:
        partes = urlsplit("")
        host = ""
        puerto = None
    return partes, host, puerto


def obtener_dominio(host):
    if host == "" or es_ip(host):
        return host
    etiquetas = host.split(".")
    if len(etiquetas) >= 3 and len(etiquetas[-1]) == 2 and etiquetas[-2] in SEGUNDO_NIVEL_PAIS:
        return ".".join(etiquetas[-3:])
    return ".".join(etiquetas[-2:])


def extraer_variables(url):
    url = url.strip()
    partes, host, puerto = separar_url(url)
    ruta = partes.path

    # www se guarda aparte y no entra en longitud/puntos/subdominios
    tiene_www = int(host.startswith("www."))
    if tiene_www:
        host = host.removeprefix("www.")
        url = re.sub(r"://www\.", "://", url, count=1, flags=re.IGNORECASE)
    url_minusculas = url.lower()

    if es_ip(host):
        tld = "ip"
    elif "." in host:
        tld = host.rsplit(".", 1)[-1]
    else:
        tld = "ninguno"

    return {
        "largo_url": len(url),
        "largo_host": len(host),
        "largo_ruta": len(ruta),
        "num_puntos": url.count("."),
        "num_guiones": url.count("-"),
        "num_diagonales": url.count("/"),
        "num_parametros": url.count("="),
        "proporcion_digitos": sum(c.isdigit() for c in url) / max(len(url), 1),
        "num_subdominios": len(host.split(".")) - len(obtener_dominio(host).split(".")),
        "usa_https": int(partes.scheme.lower() == "https"),
        "usa_ip": int(es_ip(host)),
        "tiene_arroba": int("@" in url),
        "tiene_puerto": int(puerto is not None),
        "tiene_punycode": int("xn--" in host),
        "tiene_www": tiene_www,
        "solo_pagina_principal": int(ruta in ["", "/"] and partes.query == ""),
        "http_en_ruta": int("http" in ruta.lower()),
        "acortador": int(host in ACORTADORES),
        "palabras_sospechosas": sum(palabra in url_minusculas for palabra in PALABRAS_SOSPECHOSAS),
        "tld": tld,
    }


@st.cache_data
def cargar_datos():
    original = pd.read_csv(RUTA_DATOS)
    datos = original[["url", "status"]].drop_duplicates(subset="url").reset_index(drop=True)
    datos["phishing"] = (datos["status"] == "phishing").astype(int)
    variables = pd.DataFrame([extraer_variables(u) for u in datos["url"]])
    datos = pd.concat([datos, variables], axis=1)
    # dominio solo para split train/test, no como feature
    datos["dominio"] = [obtener_dominio(separar_url(u)[1]) for u in datos["url"]]
    return original, datos


def crear_pipeline(modelo, escalar, numericas):
    transformador_numerico = StandardScaler() if escalar else "passthrough"
    preprocesamiento = ColumnTransformer([
        ("num", transformador_numerico, numericas),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                              sparse_output=False), VARIABLES_CATEGORICAS),
    ])
    return Pipeline([("preprocesamiento", preprocesamiento), ("modelo", modelo)])


def calcular_metricas(y_real, y_predicho):
    return {
        "Exactitud": accuracy_score(y_real, y_predicho),
        "Precisión": precision_score(y_real, y_predicho, zero_division=0),
        "Recall": recall_score(y_real, y_predicho),
        "F1": f1_score(y_real, y_predicho),
    }


def nivel_de_riesgo(probabilidad):
    if probabilidad >= RIESGO_ALTO:
        return "alto"
    if probabilidad >= RIESGO_MEDIO:
        return "medio"
    return "bajo"


def unir(textos):
    textos = list(textos)
    if len(textos) <= 1:
        return "".join(textos)
    return ", ".join(textos[:-1]) + " y " + textos[-1]


@st.cache_resource
def entrenar_modelos():
    _, datos = cargar_datos()
    X = datos[VARIABLES_NUMERICAS + VARIABLES_CATEGORICAS]
    y = datos["phishing"]
    grupos = datos["dominio"]

    separador = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    indices_train, indices_test = next(separador.split(X, y, groups=grupos))
    X_train, X_test = X.iloc[indices_train], X.iloc[indices_test]
    y_train, y_test = y.iloc[indices_train], y.iloc[indices_test]
    grupos_train = grupos.iloc[indices_train]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    metricas = ["accuracy", "precision", "recall", "f1"]

    modelos = {
        "Clase mayoritaria": (DummyClassifier(strategy="most_frequent"), False),
        "Regresión Logística": (LogisticRegression(max_iter=1000), True),
        "KNN": (KNeighborsClassifier(), True),
        "Árbol de Decisión": (DecisionTreeClassifier(random_state=42), False),
        "Random Forest": (RandomForestClassifier(random_state=42), False),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=42), False),
    }

    filas = []
    for nombre, (modelo, escalar) in modelos.items():
        pipeline = crear_pipeline(modelo, escalar, VARIABLES_SIN_WWW)
        resultados = cross_validate(pipeline, X_train, y_train, groups=grupos_train, cv=cv,
                                    scoring=metricas, return_train_score=True, n_jobs=-1)
        filas.append({
            "Modelo": nombre,
            "Exactitud": resultados["test_accuracy"].mean(),
            "Precisión": resultados["test_precision"].mean(),
            "Recall": resultados["test_recall"].mean(),
            "F1": resultados["test_f1"].mean(),
            "Desviación F1": resultados["test_f1"].std(),
            "F1 entrenamiento": resultados["train_f1"].mean(),
        })
    tabla_cv = pd.DataFrame(filas).sort_values("F1", ascending=False).reset_index(drop=True)

    mejor_nombre = tabla_cv.loc[0, "Modelo"]
    mejor_modelo, mejor_escalar = modelos[mejor_nombre]

    con_www = cross_validate(crear_pipeline(mejor_modelo, mejor_escalar, VARIABLES_NUMERICAS),
                             X_train, y_train, groups=grupos_train, cv=cv, scoring=metricas, n_jobs=-1)

    cv_azar = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    al_azar = cross_validate(crear_pipeline(mejor_modelo, mejor_escalar, VARIABLES_SIN_WWW),
                             X_train, y_train, cv=cv_azar, scoring=metricas, n_jobs=-1)

    comparacion_separacion = pd.DataFrame({
        "Exactitud": [tabla_cv.loc[0, "Exactitud"], al_azar["test_accuracy"].mean()],
        "F1": [tabla_cv.loc[0, "F1"], al_azar["test_f1"].mean()],
    }, index=["Por dominio", "Al azar"])

    modelo_final = crear_pipeline(mejor_modelo, mejor_escalar, VARIABLES_SIN_WWW)
    modelo_final.fit(X_train, y_train)
    referencia = crear_pipeline(DummyClassifier(strategy="most_frequent"), False, VARIABLES_SIN_WWW)
    referencia.fit(X_train, y_train)

    prediccion = modelo_final.predict(X_test)
    prediccion_referencia = referencia.predict(X_test)
    probabilidad_test = modelo_final.predict_proba(X_test)[:, 1]

    return {
        "X_train": X_train, "y_train": y_train, "grupos_train": grupos_train,
        "X_test": X_test, "y_test": y_test, "indices_test": indices_test,
        "tabla_cv": tabla_cv, "mejor_nombre": mejor_nombre,
        "f1_con_www": con_www["test_f1"].mean(), "desviacion_con_www": con_www["test_f1"].std(),
        "comparacion_separacion": comparacion_separacion,
        "modelo_final": modelo_final,
        "metricas_test": calcular_metricas(y_test, prediccion),
        "metricas_referencia": calcular_metricas(y_test, prediccion_referencia),
        "clase_mayoritaria": prediccion_referencia[0],
        "matriz": confusion_matrix(y_test, prediccion),
        "probabilidad_test": probabilidad_test,
    }


def aplicar_estilo():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Outfit:wght@400;500;600;700&display=swap');

    :root {
        --ink: #17212b;
        --muted: #5a6a78;
        --paper: #f2efe8;
        --panel: #fffdf8;
        --line: #d5cfc3;
        --accent: #0d6e63;
        --accent-soft: #d8ebe7;
        --danger: #9f2d20;
        --warn: #9a4d0f;
        --ok: #1f6b45;
        --sidebar: #141c24;
    }

    html, body, [class*="css"] {
        font-family: "Outfit", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(1200px 500px at 10% -10%, #dde9e6 0%, transparent 55%),
            radial-gradient(900px 420px at 100% 0%, #e8dfd0 0%, transparent 50%),
            linear-gradient(180deg, #f7f4ee 0%, var(--paper) 45%, #ebe6dc 100%);
        color: var(--ink);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101820 0%, var(--sidebar) 55%, #1a2733 100%);
        border-right: 1px solid #243041;
    }
    [data-testid="stSidebar"] * { color: #e8eef4 !important; }
    [data-testid="stSidebar"] .stRadio label {
        padding: 0.55rem 0.7rem;
        border-radius: 8px;
        margin-bottom: 0.25rem;
        border: 1px solid transparent;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(255,255,255,0.06);
        border-color: rgba(255,255,255,0.08);
    }

    h1, h2, h3 { font-family: "Outfit", sans-serif; letter-spacing: -0.02em; color: var(--ink); }
    h1 { font-weight: 700; font-size: 2.15rem; line-height: 1.15; margin-bottom: 0.35rem; }
    h2, h3 { font-weight: 600; }

    .hero {
        padding: 1.4rem 1.6rem 1.5rem;
        border: 1px solid var(--line);
        border-radius: 18px;
        background:
            linear-gradient(135deg, rgba(255,253,248,0.95), rgba(232,243,240,0.9));
        box-shadow: 0 10px 30px rgba(23, 33, 43, 0.06);
        margin-bottom: 1.1rem;
    }
    .hero-kicker {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 0.55rem;
    }
    .hero p {
        margin: 0.45rem 0 0;
        color: var(--muted);
        font-size: 1.05rem;
        max-width: 46rem;
    }

    .panel {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
    }

    .stat-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin: 0.9rem 0 1.1rem; }
    .stat {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 0.9rem 1rem;
    }
    .stat .label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
    .stat .value { font-size: 1.55rem; font-weight: 700; color: var(--ink); margin-top: 0.2rem; font-variant-numeric: tabular-nums; }

    .url-chip {
        font-family: "IBM Plex Mono", monospace;
        font-size: 0.92rem;
        background: #111820;
        color: #e7eef5;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        word-break: break-all;
        border: 1px solid #2a3848;
    }

    .risk-alto, .risk-medio, .risk-bajo {
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
        border: 1px solid;
        margin: 0.6rem 0 0.9rem;
        font-weight: 500;
    }
    .risk-alto { background: #f8e9e6; border-color: #e2b4ad; color: var(--danger); }
    .risk-medio { background: #f7e8d8; border-color: #e5c5a0; color: var(--warn); }
    .risk-bajo { background: #e7f3ec; border-color: #b7d8c5; color: var(--ok); }

    .note {
        color: var(--muted);
        font-size: 0.92rem;
        line-height: 1.45;
    }

    div[data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 0.75rem 0.9rem;
    }
    div[data-testid="stMetric"] label { color: var(--muted) !important; }

    .stButton > button[kind="primary"] {
        background: var(--accent) !important;
        border: none !important;
        color: white !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.2rem !important;
    }
    .stButton > button[kind="primary"]:hover {
        filter: brightness(1.05);
    }

    [data-testid="stExpander"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    .footer-meta {
        margin-top: 1.5rem;
        padding-top: 0.8rem;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: 0.82rem;
    }

    .tour {
        background: var(--panel);
        border: 1px solid var(--line);
        border-left: 4px solid var(--accent);
        border-radius: 14px;
        padding: 1rem 1.15rem 0.85rem;
        margin: 0.4rem 0 1rem;
        box-shadow: 0 8px 22px rgba(23, 33, 43, 0.05);
    }
    .tour-step {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 0.35rem;
    }
    .tour h4 {
        margin: 0 0 0.4rem;
        font-size: 1.05rem;
        color: var(--ink);
    }
    .tour p {
        margin: 0;
        color: var(--muted);
        font-size: 0.95rem;
        line-height: 1.45;
    }

    @media (max-width: 900px) {
        .stat-row { grid-template-columns: repeat(2, 1fr); }
    }
    </style>
    """, unsafe_allow_html=True)


def hero(kicker, titulo, texto):
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f"<h1 style='margin:0'>{titulo}</h1><p>{texto}</p></div>",
        unsafe_allow_html=True,
    )


def stats_html(items):
    celdas = "".join(
        f'<div class="stat"><div class="label">{lab}</div><div class="value">{val}</div></div>'
        for lab, val in items
    )
    st.markdown(f'<div class="stat-row">{celdas}</div>', unsafe_allow_html=True)


PASOS_GUIA_SIMULADOR = [
    {
        "titulo": "Qué hace esta pantalla",
        "texto": "El simulador estima si una URL se parece al phishing del dataset. "
                 "Solo lee el texto de la dirección: no abre la página ni visita el sitio.",
    },
    {
        "titulo": "Elige un ejemplo o escribe la tuya",
        "texto": "En el menú puedes escoger una de las 6 URLs de prueba (el modelo no las vio "
                 "al entrenar) o la opción para pegar tu propia URL.",
    },
    {
        "titulo": "Formato de la URL",
        "texto": "Debe empezar con http:// o https://, sin espacios. Si la copias de la barra "
                 "del navegador suele venir completa.",
    },
    {
        "titulo": "Analizar y leer el resultado",
        "texto": f"Al pulsar Analizar URL verás una probabilidad y un nivel: bajo "
                 f"(menos de {RIESGO_MEDIO:.0%}), medio o alto ({RIESGO_ALTO:.0%} o más). "
                 "Es una estimación del modelo, no una prueba de que el sitio sea seguro o no.",
    },
    {
        "titulo": "Señales y límites",
        "texto": "Abajo aparecen señales del texto (IP, @, acortador, etc.). URLs largas y "
                 "legítimas (por ejemplo portales o ServiceNow) a veces caen en riesgo medio: "
                 "el dataset asocia rutas largas con phishing. Úsalo como apoyo, no como veredicto.",
    },
]


def mostrar_guia_simulador():
    if "guia_simulador" not in st.session_state:
        st.session_state.guia_simulador = False
    if "paso_guia" not in st.session_state:
        st.session_state.paso_guia = 0

    top_izq, top_der = st.columns([4, 1])
    with top_der:
        if st.button("Ayuda", use_container_width=True, help="Guía rápida del simulador"):
            st.session_state.guia_simulador = True
            st.session_state.paso_guia = 0

    if not st.session_state.guia_simulador:
        return

    total = len(PASOS_GUIA_SIMULADOR)
    paso = min(max(st.session_state.paso_guia, 0), total - 1)
    st.session_state.paso_guia = paso
    actual = PASOS_GUIA_SIMULADOR[paso]

    st.markdown(
        f'<div class="tour"><div class="tour-step">Guía · paso {paso + 1} de {total}</div>'
        f'<h4>{actual["titulo"]}</h4><p>{actual["texto"]}</p></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, _ = st.columns([1, 1, 1, 2])
    with c1:
        if st.button("Anterior", disabled=(paso == 0), use_container_width=True):
            st.session_state.paso_guia = paso - 1
            st.rerun()
    with c2:
        if paso < total - 1:
            if st.button("Siguiente", type="primary", use_container_width=True):
                st.session_state.paso_guia = paso + 1
                st.rerun()
        else:
            if st.button("Listo", type="primary", use_container_width=True):
                st.session_state.guia_simulador = False
                st.session_state.paso_guia = 0
                st.rerun()
    with c3:
        if st.button("Saltar", use_container_width=True):
            st.session_state.guia_simulador = False
            st.session_state.paso_guia = 0
            st.rerun()


if not RUTA_DATOS.exists():
    st.error("No se encontró dataset_phishing.csv. Debe estar en la misma carpeta que este script.")
    st.stop()

aplicar_estilo()
original, datos = cargar_datos()

with st.sidebar:
    st.markdown("### Antes de hacer clic")
    st.caption("Inteligencia Artificial I")
    st.caption("Christopher Brandon Reeker Cireno · #610220")
    st.caption("Ruth Elizabeth Soriano Barrera · #637044")
    st.markdown("---")
    opcion = st.radio(
        "Secciones",
        [
            "1. Contexto y Problema",
            "2. Análisis Exploratorio de Datos (EDA)",
            "3. Evaluación del Modelo",
            "4. Predicción en Vivo",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Clasificación supervisada · solo texto de la URL · la app no abre enlaces")


if opcion == "1. Contexto y Problema":
    hero(
        "Proyecto final · phishing",
        "Antes de hacer clic",
        "Un clasificador que estima, solo con el texto de una URL, qué tanto se parece "
        "a las direcciones de phishing del dataset. Es una señal de apoyo, no un veredicto.",
    )

    stats_html([
        ("URLs originales", f"{len(original):,}"),
        ("Columnas originales", f"{original.shape[1]}"),
        ("Legítimas", f"{(original['status'] == 'legitimate').sum():,}"),
        ("Phishing", f"{(original['status'] == 'phishing').sum():,}"),
    ])

    c1, c2 = st.columns((1.15, 0.85), gap="large")
    with c1:
        st.subheader("El problema")
        st.write(
            "El phishing imita sitios confiables para robar datos. Antes de abrir un enlace "
            "casi solo ves la URL, y a simple vista cuesta distinguir si es segura."
        )
        st.subheader("Qué hace esta app")
        st.write(
            "Calculamos variables propias a partir de la URL (longitud, puntos, https, "
            "palabras como login/verify, etc.) y comparamos varios modelos vistos en clase. "
            "La predicción en vivo usa el mismo pipeline; la app nunca abre la página."
        )
    with c2:
        st.subheader("Datos")
        st.write(
            "Hannousse y Yahiouche (2021), *Web page phishing detection* (Mendeley / Kaggle, "
            "CC BY 4.0). Construcción en mayo de 2020: legítimas de sitios muy visitados; "
            "phishing de PhishTank y OpenPhish."
        )
        st.write(f"El CSV trae {original.shape[1] - 2} variables ya calculadas; nosotros no usamos "
                 "las de contenido de página ni WHOIS/tráfico porque implicarían visitar o consultar "
                 "servicios externos.")

    repetidas = len(original) - len(datos)
    sin_protocolo = datos["url"].str.lower().str.replace(r"^https?://(www\.)?", "", regex=True)
    casi_repetidas = sin_protocolo.str.rstrip("/").duplicated().sum()
    constantes = [c for c in original.columns if original[c].nunique() == 1]

    with st.expander("Limpieza y decisiones de variables", expanded=False):
        st.markdown(f"""
- Sin nulos ({original.isnull().sum().sum()}) ni filas duplicadas ({original.duplicated().sum()}).
- Se quitó **{repetidas}** URL repetida → quedan **{len(datos):,}**.
- Hay **{casi_repetidas}** URLs casi iguales (http/https, www o `/` final); se agrupa por dominio al evaluar.
- No usamos las 24 variables de contenido ni las 7 de servicios externos; {len(constantes)} columnas son constantes.
- Entrenamos con **{len(VARIABLES_NUMERICAS) + len(VARIABLES_CATEGORICAS)} variables propias**
  (misma función que la predicción en vivo). Etiqueta: 1 = phishing, 0 = legítima.
        """)

    with st.expander("Limitaciones (importante para la defensa)", expanded=False):
        st.markdown("""
- Datos de 2020; el phishing cambia rápido.
- El dataset está balanceado 50/50 a propósito; en la vida real el phishing es mucho menos frecuente.
- Solo se analiza el texto de la URL (no la página, el certificado ni el destino de un acortador).
- Empezar con `www` separa mucho las clases aquí, pero puede ser artefacto del muestreo: los modelos no usan esa variable.
- Son asociaciones, no causas.
        """)

    st.subheader("Vista previa")
    st.dataframe(
        datos[["url", "status", "largo_url", "num_puntos", "usa_https", "tld"]].head(10),
        hide_index=True,
        width="stretch",
    )
    st.markdown(
        '<div class="footer-meta">Reeker Cireno · Soriano Barrera · Inteligencia Artificial I</div>',
        unsafe_allow_html=True,
    )


elif opcion == "2. Análisis Exploratorio de Datos (EDA)":
    hero(
        "Exploración",
        "Qué se ve en los datos antes de modelar",
        "Gráficas descriptivas del corpus. Muestran asociaciones en este dataset, no causas.",
    )

    phishing = datos[datos["phishing"] == 1]
    legitimas = datos[datos["phishing"] == 0]
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("¿Las URLs de phishing son más largas?")
        limite = 200
        grafica = datos[datos["largo_url"] <= limite].copy()
        grafica["Clase"] = grafica["status"].map({"legitimate": "Legítima", "phishing": "Phishing"})
        fig, ax = plt.subplots(figsize=(6, 3.8))
        fig.patch.set_facecolor("#fffdf8")
        ax.set_facecolor("#fffdf8")
        sns.histplot(data=grafica, x="largo_url", hue="Clase", hue_order=["Legítima", "Phishing"],
                     palette=["#3d6b8e", "#c45c3e"], bins=50, stat="percent", common_norm=False,
                     element="step", ax=ax)
        ax.set_xlabel("Caracteres de la URL (sin contar www.)")
        ax.set_ylabel("% de URLs de su clase")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)
        st.markdown(
            f'<p class="note">Mediana: {phishing["largo_url"].median():.0f} (phishing) vs '
            f'{legitimas["largo_url"].median():.0f} (legítimas). Las curvas se enciman; la longitud sola '
            f'no basta. Omitimos {(datos["largo_url"] > limite).sum()} URLs de más de {limite} caracteres.</p>',
            unsafe_allow_html=True,
        )

    with col2:
        st.subheader("Señales por clase")
        senales = pd.DataFrame({
            "https": datos["usa_https"],
            "www": datos["tiene_www"],
            "solo inicio": datos["solo_pagina_principal"],
            "palabras sospechosas": (datos["palabras_sospechosas"] > 0).astype(int),
            "IP": datos["usa_ip"],
            "@": datos["tiene_arroba"],
        })
        tabla = senales.groupby(datos["status"]).mean().T * 100
        tabla = tabla.rename(columns={"legitimate": "Legítimas", "phishing": "Phishing"})
        st.bar_chart(tabla, horizontal=True, stack=False, sort=False, color=["#3d6b8e", "#c45c3e"])
        st.markdown(
            f'<p class="note">https lo usa {phishing["usa_https"].mean() * 100:.1f}% del phishing vs '
            f'{legitimas["usa_https"].mean() * 100:.1f}% de legítimas. Palabras tipo login/verify: '
            f'{(phishing["palabras_sospechosas"] > 0).mean() * 100:.1f}% vs '
            f'{(legitimas["palabras_sospechosas"] > 0).mean() * 100:.1f}%. '
            f'Las {datos["usa_ip"].sum()} URLs con IP y las {datos["tiene_arroba"].sum()} con @ son todas phishing, pero son pocas.</p>',
            unsafe_allow_html=True,
        )

    st.subheader("¿El www es una señal real?")
    st.markdown(
        f'<p class="note">{legitimas["tiene_www"].mean() * 100:.1f}% de las legítimas empiezan con www, '
        f'contra {phishing["tiene_www"].mean() * 100:.1f}% del phishing. Puede venir de cómo se armó el '
        f'dataset (sitios muy visitados suelen llevar www). Por eso no entra al modelo ni se cuenta en '
        f'longitud/puntos/subdominios. En evaluación medimos cuánto cambiaría el F1 si se agregara.</p>',
        unsafe_allow_html=True,
    )

    st.subheader("¿Por qué separar por dominio?")
    conteo = datos.groupby("dominio")["phishing"].agg(["size", "nunique"])
    st.markdown(
        f'<p class="note">{len(conteo):,} dominios distintos; '
        f'{conteo.loc[conteo["size"] > 1, "size"].sum():,} URLs comparten dominio. '
        f'El más repetido ({conteo["size"].idxmax()}) tiene {conteo["size"].max()} URLs. '
        f'Si el mismo dominio cae en train y test, el modelo puede “reconocer el sitio” en lugar de '
        f'detectar phishing. Por eso cada dominio queda completo de un solo lado.</p>',
        unsafe_allow_html=True,
    )


elif opcion == "3. Evaluación del Modelo":
    hero(
        "Modelado",
        "Comparación y prueba reservada",
        "Validación cruzada agrupada por dominio; el conjunto de prueba se usa una sola vez al final.",
    )

    with st.spinner("Entrenando y validando modelos (solo la primera vez)..."):
        res = entrenar_modelos()

    tabla_cv = res["tabla_cv"]
    mejor = tabla_cv.iloc[0]
    desviacion = mejor["Desviación F1"]
    diferencias = mejor["F1"] - tabla_cv["F1"]
    cercanos = tabla_cv[(diferencias > 0) & (diferencias < desviacion)]
    lejanos = tabla_cv[diferencias >= desviacion]
    memorizan = tabla_cv[tabla_cv["F1 entrenamiento"] > 0.95]
    referencia_cv = tabla_cv[tabla_cv["Modelo"] == "Clase mayoritaria"].iloc[0]
    etiqueta_mayoritaria = "phishing" if res["clase_mayoritaria"] == 1 else "legítima"
    con_www = res["f1_con_www"]

    with st.expander("Cómo se evaluó", expanded=True):
        st.markdown(f"""
- **Split por dominio:** {len(res['y_train']):,} train / {len(res['y_test']):,} test
  ({res['y_train'].mean() * 100:.1f}% y {res['y_test'].mean() * 100:.1f}% phishing).
- **Variables:** {len(VARIABLES_SIN_WWW) + len(VARIABLES_CATEGORICAS)} propias, sin `tiene_www`.
- **Elección:** CV de 5 folds agrupada por dominio; escalado/encoding dentro del Pipeline.
- **Criterio:** F1 de la clase phishing.
        """)

    st.subheader("Comparación (validación cruzada)")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.bar_chart(tabla_cv.set_index("Modelo")["F1"], horizontal=True, sort=False, color="#0d6e63")
    with col2:
        st.dataframe(tabla_cv.set_index("Modelo").round(3), width="stretch")

    st.markdown(
        f'<p class="note"><b>{mejor["Modelo"]}</b> lidera con F1 {mejor["F1"]:.3f} '
        f'(desv. {desviacion:.3f}). Frente a '
        f'{unir(f"{m} ({f:.3f})" for m, f in zip(cercanos["Modelo"], cercanos["F1"]))}, '
        f'la diferencia es menor que esa desviación; frente a '
        f'{unir(f"{m} ({f:.3f})" for m, f in zip(lejanos["Modelo"], lejanos["F1"]))}, es mayor. '
        f'La clase mayoritaria predice siempre {etiqueta_mayoritaria} '
        f'(piso a superar). '
        f'{unir(f"{m} ({e:.3f})" for m, e in zip(memorizan["Modelo"], memorizan["F1 entrenamiento"]))} '
        f'tienen F1 de entrenamiento &gt; 0.95: memorizan parte del train.</p>',
        unsafe_allow_html=True,
    )

    st.subheader("¿Cuánto depende del www?")
    m1, m2 = st.columns(2)
    m1.metric(f"F1 sin www ({mejor['Modelo']})", f"{mejor['F1']:.3f}")
    m2.metric(f"F1 con www", f"{con_www:.3f}", delta=f"{con_www - mejor['F1']:.3f}", delta_color="off")
    st.caption(
        f"Sube {con_www - mejor['F1']:.3f}, menos que la variación entre folds ({desviacion:.3f}). "
        "Preferimos no usarla."
    )

    st.subheader("Separar al azar vs por dominio")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.bar_chart(res["comparacion_separacion"], stack=False, sort=False, color=["#3d6b8e", "#0d6e63"])
    with col2:
        comparacion = res["comparacion_separacion"]
        diferencia = comparacion.loc["Al azar", "F1"] - comparacion.loc["Por dominio", "F1"]
        st.metric("F1 por dominio", f"{comparacion.loc['Por dominio', 'F1']:.3f}")
        st.metric("F1 al azar", f"{comparacion.loc['Al azar', 'F1']:.3f}",
                  delta=f"{diferencia:.3f}", delta_color="off")
        st.caption(
            f"Al azar el F1 sube {diferencia:.3f} porque URLs del mismo sitio se filtran entre "
            "train y validación. La cifra por dominio es la más honesta para sitios nuevos."
        )

    st.subheader(f"Resultado en prueba · {mejor['Modelo']} sin www")
    metricas = res["metricas_test"]
    referencia = res["metricas_referencia"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exactitud", f"{metricas['Exactitud']:.1%}")
    c2.metric("Precisión", f"{metricas['Precisión']:.1%}")
    c3.metric("Recall", f"{metricas['Recall']:.1%}")
    c4.metric("F1", f"{metricas['F1']:.3f}")

    st.dataframe(
        pd.DataFrame([metricas, referencia],
                     index=[f"{mejor['Modelo']} sin www", "Clase mayoritaria"]).round(3),
        width="stretch",
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        fig.patch.set_facecolor("#fffdf8")
        sns.heatmap(res["matriz"], annot=True, fmt="d", cmap="GnBu", cbar=False, ax=ax,
                    xticklabels=["Legítima", "Phishing"], yticklabels=["Legítima", "Phishing"])
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        tn, fp, fn, tp = res["matriz"].ravel()
        st.markdown(f"""
- **Detectados:** {tp} de {tp + fn}
- **Falsos negativos:** {fn} (el error más caro)
- **Falsas alarmas:** {fp} de {tn + fp}
- **Prueba vs CV:** F1 {metricas['F1']:.3f} vs {mejor['F1']:.3f} ± {desviacion:.3f}
- **Vs referencia:** +{(metricas['Exactitud'] - referencia['Exactitud']) * 100:.1f} pts de exactitud
        """)

    st.markdown(f"""
**Por qué {mejor['Modelo']}:** mejor F1 en CV; combina árboles y captura relaciones no lineales.
**Contra:** menos interpretable que la logística; F1 train {mejor['F1 entrenamiento']:.3f} vs
validación {mejor['F1']:.3f}. **Límite:** solo texto de URL, datos 2020, balance 50/50 artificial.
    """)


elif opcion == "4. Predicción en Vivo":
    hero(
        "Simulador",
        "Revisa una URL",
        f"Pega una dirección completa (http/https). La app no abre el enlace. "
        f"Bajo &lt; {RIESGO_MEDIO:.0%} · medio {RIESGO_MEDIO:.0%}–{RIESGO_ALTO:.0%} · "
        f"alto ≥ {RIESGO_ALTO:.0%}.",
    )
    mostrar_guia_simulador()

    with st.spinner("Preparando el modelo..."):
        res = entrenar_modelos()

    datos_prueba = datos.loc[res["X_test"].index]
    ejemplos = pd.concat([
        datos_prueba[datos_prueba["phishing"] == 0].sample(3, random_state=42),
        datos_prueba[datos_prueba["phishing"] == 1].sample(3, random_state=42),
    ]).sample(frac=1, random_state=42)

    propia = "Escribir mi propia URL"
    eleccion = st.selectbox("URL a revisar", [propia] + list(ejemplos["url"]))
    st.caption("Los 6 ejemplos salen del conjunto de prueba (el modelo no los vio al entrenar).")

    if eleccion == propia:
        url = st.text_input("URL", placeholder="https://www.ejemplo.com/inicio").strip()
    else:
        url = eleccion

    analizar = st.button("Analizar URL", type="primary")

    if analizar:
        partes, host, puerto = separar_url(url)

        if url == "":
            st.warning("Escribe o pega una URL.")
        elif len(url.split()) > 1:
            st.warning("Una URL no lleva espacios.")
        elif not url.lower().startswith(("http://", "https://")):
            st.warning("Debe empezar con http:// o https:// (cópiala de la barra del navegador).")
        elif host == "" or ("." not in host and not es_ip(host)):
            st.warning("URL mal formada o sin dominio válido.")
        else:
            variables = extraer_variables(url)
            entrada = pd.DataFrame([variables])[VARIABLES_NUMERICAS + VARIABLES_CATEGORICAS]
            probabilidad = res["modelo_final"].predict_proba(entrada)[0, 1]
            nivel = nivel_de_riesgo(probabilidad)

            st.markdown(f'<div class="url-chip">{url}</div>', unsafe_allow_html=True)

            largo_maximo = datos["url"].str.len().max()
            if len(url) > largo_maximo:
                st.warning(
                    f"Tiene {len(url):,} caracteres (máx. del dataset: {largo_maximo:,}). "
                    "El resultado es menos confiable."
                )

            col1, col2 = st.columns([1, 1.4], gap="large")
            with col1:
                st.metric("Probabilidad estimada", f"{probabilidad:.1%}")
            with col2:
                st.progress(float(probabilidad), text=f"Nivel: {nivel}")
                if nivel == "alto":
                    st.markdown(
                        '<div class="risk-alto">Riesgo alto: se parece mucho al phishing del dataset. '
                        "No abras ni escribas datos; si dice ser tu banco o escuela, entra escribiendo "
                        "tú la dirección oficial.</div>",
                        unsafe_allow_html=True,
                    )
                elif nivel == "medio":
                    st.markdown(
                        '<div class="risk-medio">Riesgo medio: señales mixtas. Revisa el dominio '
                        "con cuidado y no escribas contraseñas si llegaste por un enlace.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="risk-bajo">Riesgo bajo: se parece poco al phishing del dataset. '
                        "No garantiza seguridad: el modelo no ve la página.</div>",
                        unsafe_allow_html=True,
                    )

            if eleccion != propia:
                real = ejemplos.loc[ejemplos["url"] == url, "phishing"].iloc[0]
                predicha = res["modelo_final"].predict(entrada)[0]
                etiqueta_real = "phishing" if real == 1 else "legítima"
                etiqueta_predicha = "phishing" if predicha == 1 else "legítima"
                resultado = "acertó" if real == predicha else "se equivocó (error de la matriz de la sección 3)"
                st.info(
                    f"Etiqueta real: **{etiqueta_real}**. Predicción: **{etiqueta_predicha}** ({resultado})."
                )

            prueba = pd.DataFrame({
                "nivel": [nivel_de_riesgo(p) for p in res["probabilidad_test"]],
                "phishing": res["y_test"].to_numpy(),
            })
            mismo_nivel = prueba[prueba["nivel"] == nivel]
            st.caption(
                f"Probabilidad del modelo, no riesgo real comprobado. En prueba, "
                f"{len(mismo_nivel):,} URLs quedaron en riesgo {nivel} y "
                f"{mismo_nivel['phishing'].mean():.0%} eran phishing "
                f"(el test tiene {res['y_test'].mean():.0%} phishing; en la vida real es menor)."
            )

            st.subheader("Señales en esta URL")
            palabras = [p for p in PALABRAS_SOSPECHOSAS if p in url.lower()]
            senales = {
                "usa_ip": "Usa IP en lugar de dominio",
                "tiene_arroba": "Tiene @ (el navegador puede ignorar lo anterior)",
                "acortador": "Usa acortador (oculta el destino)",
                "tiene_punycode": "Tiene punycode (xn--)",
                "palabras_sospechosas": f"Palabras típicas de phishing: {unir(palabras)}",
                "http_en_ruta": "Tiene http dentro de la ruta",
                "tiene_puerto": "Indica puerto (ej. :8080)",
            }
            encontradas = []
            for variable, texto in senales.items():
                if variables[variable] > 0:
                    con_senal = datos[datos[variable] > 0]
                    encontradas.append(
                        f"- **{texto}.** En el dataset, {con_senal['phishing'].mean():.0%} de "
                        f"{len(con_senal):,} URLs con esta señal eran phishing."
                    )
            if variables["usa_https"] == 0:
                sin_https = datos[datos["usa_https"] == 0]
                encontradas.append(
                    f"- **Sin https.** Señal débil: {sin_https['phishing'].mean():.0%} de "
                    f"{len(sin_https):,} sin https eran phishing."
                )

            if encontradas:
                st.markdown("\n".join(encontradas))
            else:
                st.write(
                    "Sin señales fuertes (IP, @, acortador, punycode, palabras sospechosas, "
                    "http en ruta, puerto ni falta de https)."
                )

            phishing = datos[datos["phishing"] == 1]
            legitimas = datos[datos["phishing"] == 0]
            st.caption(
                f"También cuenta longitud ({variables['largo_url']:,} caracteres sin www; "
                f"mediana {legitimas['largo_url'].median():.0f} legítimas / "
                f"{phishing['largo_url'].median():.0f} phishing), puntos, guiones, diagonales, "
                f"dígitos, subdominios y TLD ({variables['tld']})."
            )

    google = datos[datos["url"].str.contains(r"://(?:docs|drive)\.google\.com", regex=True)]
    st.markdown(
        f'<div class="footer-meta">Nota: URLs largas tipo Docs/Drive pueden marcarse alto. '
        f'En este dataset, {google["phishing"].mean():.0%} de {len(google)} URLs de '
        f"docs/drive.google.com eran phishing, así que el modelo asoció rutas largas con códigos "
        f"a phishing.</div>",
        unsafe_allow_html=True,
    )
