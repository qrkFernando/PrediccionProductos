from __future__ import annotations

import html
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from smartstock import ARTIFACTS_DIR, DATA_PATH, METRICS_PATH, MODEL_PATH, build_artifacts


st.set_page_config(page_title="MASS SmartStock", page_icon="📦", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
:root { --ink:#171923; --muted:#777b88; --line:#e9eaf0; --paper:#ffffff; --canvas:#f5f6f9; --accent:#e45136; }
html, body, [class*="css"] { font-family:'DM Sans',-apple-system,BlinkMacSystemFont,sans-serif; color:var(--ink); }
.stApp { background:var(--canvas); }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.4rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#626675; }
.block-container { padding:1.25rem 2.1rem 2.5rem; max-width:1500px; }
h1,h2,h3 { color:#171923 !important; letter-spacing:-.035em; }
h1 { font-size:1.85rem !important; font-weight:700 !important; margin:0 0 .12rem !important; }
h2 { font-size:1.18rem !important; font-weight:700 !important; }
h3 { font-size:1rem !important; font-weight:700 !important; }
.section-title { color:#171923 !important; }
.stMarkdown p { color:#444753; }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stDeployButton"], #MainMenu, footer { visibility:hidden; }
.muted { color:var(--muted); font-size:.88rem; }
.brand { font-size:1.6rem; font-weight:700; letter-spacing:-.07em; color:#171923; padding:.2rem .1rem .25rem; }
.brand span { color:var(--accent); }
.brand-sub { color:#858895; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; margin:.05rem 0 1.5rem .12rem; }
.nav-label { color:#9b9eaa; font-size:.67rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin:.7rem 0 .25rem .4rem; }
.user-chip { display:flex; justify-content:flex-end; align-items:center; gap:10px; color:#242632; font-size:.84rem; }
.avatar { width:34px; height:34px; border-radius:50%; background:#ececf1; display:inline-flex; align-items:center; justify-content:center; font-weight:700; }
.kpi { background:#fff; border:1px solid var(--line); border-radius:13px; padding:17px 18px 15px; min-height:112px; box-shadow:0 2px 8px rgba(25,27,42,.025); }
.kpi-top { display:flex; align-items:center; justify-content:space-between; color:#737784; font-size:.78rem; }
.kpi-icon { width:29px; height:29px; border-radius:50%; background:#f1f1f5; display:inline-flex; align-items:center; justify-content:center; color:#20212b; font-size:.85rem; }
.kpi-value { font-size:1.62rem; font-weight:700; letter-spacing:-.055em; margin-top:7px; color:#191a23; line-height:1.05; }
.kpi-note { color:#858894; font-size:.72rem; margin-top:6px; }
.section-title { font-weight:700; font-size:.97rem; letter-spacing:-.02em; margin-bottom:1px; }
.section-sub { color:#858894; font-size:.76rem; margin-bottom:12px; }
.pill { display:inline-block; background:#f0f0f4; border-radius:99px; padding:4px 9px; color:#333542; font-size:.68rem; }
.notice { border:1px solid #f1ded8; border-left:3px solid var(--accent); border-radius:9px; padding:11px 13px; background:#fff9f7; color:#68636a; font-size:.8rem; }
.data-table { width:100%; border-collapse:collapse; font-size:.78rem; color:#292b35; }
.data-table th { text-align:left; padding:9px 10px; background:#f6f6f8; color:#666a76; font-weight:600; border-bottom:1px solid #e9eaf0; }
.data-table td { padding:9px 10px; border-bottom:1px solid #f0f0f3; }
.data-table tr:last-child td { border-bottom:0; }
.data-table-wrap { width:100%; overflow-x:auto; border:1px solid #e9eaf0; border-radius:9px; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-radius:13px; border-color:var(--line); box-shadow:0 2px 8px rgba(25,27,42,.025); }
div[data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius:13px; padding:18px; }
div[data-testid="stButton"] button[kind="primary"], div[data-testid="stFormSubmitButton"] button { background:#171923; border:0; border-radius:99px; padding:.48rem 1.15rem; font-weight:600; }
div[data-testid="stButton"] button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] button:hover { background:#343644; color:white; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:9px; overflow:hidden; }
div[data-testid="stAlert"] { border-radius:10px; }
hr { border-color:var(--line); }
@media (max-width: 900px) { .block-container { padding:.8rem 1rem 2rem; } .kpi { min-height:100px; padding:13px; } }
</style>
""", unsafe_allow_html=True)

if not all(path.exists() for path in (DATA_PATH, METRICS_PATH, MODEL_PATH)):
    build_artifacts()

df = pd.read_csv(DATA_PATH)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
bundle = joblib.load(MODEL_PATH)
model, features = bundle["model"], bundle["features"]
class_counts = df["nivel_demanda"].value_counts().reindex(["Alta", "Media", "Baja"]).fillna(0).astype(int)


def kpi_card(label: str, value: str, icon: str, note: str) -> None:
    st.markdown(f"""
    <div class="kpi">
      <div class="kpi-top"><span>{html.escape(label)}</span><span class="kpi-icon">{icon}</span></div>
      <div class="kpi-value">{html.escape(value)}</div>
      <div class="kpi-note">{html.escape(note)}</div>
    </div>
    """, unsafe_allow_html=True)


def section_heading(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def html_table(frame: pd.DataFrame) -> None:
    headers = "".join(f"<th>{html.escape(str(column))}</th>" for column in frame.columns)
    body = []
    for row in frame.itertuples(index=False, name=None):
        body.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>")
    st.markdown(f'<div class="data-table-wrap"><table class="data-table"><thead><tr>{headers}</tr></thead><tbody>{"".join(body)}</tbody></table></div>', unsafe_allow_html=True)


def chart_style(ax):
    ax.set_facecolor("white")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#e7e8ed")
    ax.tick_params(axis="both", colors="#858894", labelsize=8, length=0, pad=7)
    ax.grid(axis="y", color="#ececf1", linewidth=.8)
    ax.set_axisbelow(True)


def demand_line_chart(frame: pd.DataFrame):
    chart = frame.copy()
    chart["fecha_referencia"] = pd.to_datetime(chart["fecha_referencia"])
    monthly = chart.groupby(chart["fecha_referencia"].dt.to_period("M"))["unidades_periodo_objetivo"].mean()
    fig, ax = plt.subplots(figsize=(7.3, 2.6), dpi=150)
    chart_style(ax)
    ax.plot(monthly.index.astype(str), monthly.values, color="#171923", linewidth=2.4, marker="o", markersize=4.5,
            markerfacecolor="white", markeredgewidth=1.7, markeredgecolor="#171923")
    ax.fill_between(range(len(monthly)), monthly.values, min(monthly.values) - 2, color="#171923", alpha=.045)
    ax.set_ylabel("Unidades promedio", color="#858894", fontsize=8, labelpad=9)
    ax.set_xlabel("")
    ax.set_ylim(bottom=max(0, min(monthly.values) - 3))
    ax.margins(x=.035)
    fig.tight_layout(pad=.8)
    return fig


def category_bar_chart(frame: pd.DataFrame):
    avg = frame.groupby("categoria")["unidades_periodo_objetivo"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 2.6), dpi=150)
    ax.set_facecolor("white")
    ax.barh(avg.index, avg.values, color=["#bfc1ca" if i < len(avg)-1 else "#e45136" for i in range(len(avg))], height=.58)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", colors="#6f7380", labelsize=8, length=0, pad=6)
    ax.grid(axis="x", color="#ececf1", linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Unidades promedio del periodo", color="#858894", fontsize=8, labelpad=8)
    fig.tight_layout(pad=.8)
    return fig


def sidebar_nav() -> str:
    with st.sidebar:
        st.markdown('<div class="brand">MASS<span>.</span></div><div class="brand-sub">SmartStock · Retail Intelligence</div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Panel</div>', unsafe_allow_html=True)
        page = st.radio("Navegación", ["Resumen", "Analítica", "Modelo", "Simulador", "Conclusiones"],
                        label_visibility="collapsed", format_func=lambda item: {
                            "Resumen": "▦   Resumen", "Analítica": "◷   Analítica", "Modelo": "⌘   Modelo predictivo",
                            "Simulador": "↗   Simulador", "Conclusiones": "☷   Conclusiones"}[item])
        st.markdown('<div class="nav-label" style="margin-top:1.5rem">Proyecto</div>', unsafe_allow_html=True)
        st.caption("Prototipo académico\n\nDatos 100% simulados")
        st.markdown("---")
        st.download_button("↓  Descargar datos CSV", df.to_csv(index=False).encode("utf-8"),
                           "ventas_simuladas.csv", "text/csv", width="stretch")
        return page


page = sidebar_nav()

top_left, top_right = st.columns([4, 1.4], vertical_alignment="center")
with top_left:
    st.text_input("⌕  Buscar en el panel", placeholder="Buscar categoría o código de producto", label_visibility="collapsed")
with top_right:
    st.markdown('<div class="user-chip"><span class="avatar">MS</span><span><b>MASS SmartStock</b><br><span class="muted">Entorno de demostración</span></span></div>', unsafe_allow_html=True)

st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
title_map = {
    "Resumen": ("Resumen", "Vista general de demanda y actividad del inventario simulado"),
    "Analítica": ("Analítica de productos", "Explora la distribución de unidades y niveles de demanda"),
    "Modelo": ("Desempeño del modelo", "Evaluación del árbol de decisión sobre el conjunto de prueba"),
    "Simulador": ("Simulador de demanda", "Prueba cómo responde el clasificador ante diferentes señales"),
    "Conclusiones": ("Conclusiones", "Alcance y siguientes pasos del prototipo"),
}
page_title, page_description = title_map[page]
heading, badge = st.columns([4, 1.3], vertical_alignment="bottom")
with heading:
    st.title(page_title)
    st.markdown(f'<div class="muted">{html.escape(page_description)}</div>', unsafe_allow_html=True)
with badge:
    st.markdown('<div style="text-align:right"><span class="pill">●  MUESTRA SIMULADA</span></div>', unsafe_allow_html=True)
st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)


if page == "Resumen":
    left, right = st.columns([1.12, 1.45], gap="medium")
    with left:
        card_rows = [("Registros analizados", f"{len(df):,}", "▤", "Base de datos generada"),
                     ("Demanda alta", f"{class_counts['Alta']:,}", "↗", "Registros clasificados como alta"),
                     ("Clases de demanda", "03", "◉", "Baja · Media · Alta"),
                     ("Accuracy de prueba", f"{metrics['accuracy']:.1%}", "⌁", "Evaluación sobre 200 filas")]
        for row in (card_rows[:2], card_rows[2:]):
            c1, c2 = st.columns(2, gap="small")
            for col, values in zip((c1, c2), row):
                with col:
                    kpi_card(*values)
            st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            section_heading("Tendencia de ventas", "Promedio mensual de unidades en el periodo objetivo · 2025 simulado")
            st.pyplot(demand_line_chart(df), width="stretch")
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    ca, cb, cc = st.columns([1.0, 1.35, .9], gap="medium")
    with ca:
        with st.container(border=True):
            section_heading("Categorías con mayor rotación", "Promedio de unidades por categoría")
            st.pyplot(category_bar_chart(df), width="stretch")
    with cb:
        with st.container(border=True):
            section_heading("Productos destacados", "Mayor número de unidades en la muestra")
            top = df.nlargest(5, "unidades_periodo_objetivo")[["codigo_producto", "categoria", "unidades_periodo_objetivo", "nivel_demanda"]].copy()
            top.columns = ["Código", "Categoría", "Unidades", "Demanda"]
            html_table(top)
    with cc:
        with st.container(border=True):
            section_heading("Niveles de demanda", "Distribución de registros")
            for level, amount, color in [("Alta", class_counts["Alta"], "#e45136"),
                                         ("Media", class_counts["Media"], "#282a35"),
                                         ("Baja", class_counts["Baja"], "#aeb1bc")]:
                pct = amount / len(df) * 100
                st.markdown(f'<div style="display:flex;justify-content:space-between;font-size:.8rem;margin:14px 0 5px"><span>{level}</span><b>{amount:,} <span style="color:#898c98;font-weight:400">({pct:.1f}%)</span></b></div><div style="height:7px;background:#eeeef2;border-radius:10px"><div style="width:{pct:.1f}%;height:7px;background:{color};border-radius:10px"></div></div>', unsafe_allow_html=True)
            st.markdown('<div style="height:16px"></div><div class="muted">Las clases se determinan con umbrales didácticos de unidades simuladas.</div>', unsafe_allow_html=True)
    st.markdown('<div class="notice">Prototipo académico: los datos y resultados mostrados son simulados y no corresponden a información interna de Tiendas MASS.</div>', unsafe_allow_html=True)

elif page == "Analítica":
    top1, top2 = st.columns([1.5, 1], gap="medium")
    with top1:
        with st.container(border=True):
            section_heading("Tendencia mensual", "Promedio de unidades vendidas en los periodos simulados")
            st.pyplot(demand_line_chart(df), width="stretch")
    with top2:
        with st.container(border=True):
            section_heading("Demanda por categoría", "Unidades objetivo promedio")
            st.pyplot(category_bar_chart(df), width="stretch")
    l, r = st.columns(2, gap="medium")
    with l:
        with st.container(border=True):
            section_heading("Mayor demanda", "Productos con más unidades en la muestra")
            html_table(df.nlargest(10, "unidades_periodo_objetivo")[["codigo_producto", "categoria", "unidades_periodo_objetivo", "nivel_demanda"]])
    with r:
        with st.container(border=True):
            section_heading("Menor demanda", "Productos con menos unidades en la muestra")
            html_table(df.nsmallest(10, "unidades_periodo_objetivo")[["codigo_producto", "categoria", "unidades_periodo_objetivo", "nivel_demanda"]])

elif page == "Modelo":
    metric_cols = st.columns(4, gap="small")
    for col, name, label, icon, note in zip(metric_cols,
            ["accuracy", "precision_macro", "recall_macro", "f1_macro"],
            ["Accuracy", "Precision macro", "Recall macro", "F1 macro"], ["▣", "◎", "↗", "⌁"],
            ["Predicciones correctas", "Exactitud por clase", "Cobertura por clase", "Balance precision/recall"]):
        with col:
            kpi_card(label, f"{metrics[name]:.1%}", icon, note)
    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.35], gap="medium")
    with left:
        with st.container(border=True):
            section_heading("Matriz de confusión", "Filas: clase real · Columnas: clase predicha")
            cm = pd.DataFrame(metrics["confusion_matrix"], index=metrics["labels"], columns=metrics["labels"])
            cm.index.name = "Real ↓ / Predicción →"
            html_table(cm.reset_index())
            st.caption("La clase Media concentra la mayor cantidad de errores de clasificación.")
        with st.container(border=True):
            section_heading("Variables importantes", "Importancia calculada por las divisiones del árbol")
            imp = pd.read_csv(ARTIFACTS_DIR / "importancia_variables.csv").head(8).sort_values("importancia")
            fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=140)
            ax.barh(imp["variable"], imp["importancia"], color="#282a35")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(axis="both", labelsize=8, colors="#696d79", length=0)
            ax.grid(axis="x", color="#ececf1"); ax.set_axisbelow(True); fig.tight_layout()
            st.pyplot(fig, width="stretch")
    with right:
        with st.container(border=True):
            section_heading("Árbol de decisión", "Profundidad máxima de cinco niveles")
            st.image(str(ARTIFACTS_DIR / "arbol_decision.png"), width="stretch")
    st.markdown('<div class="notice">Métricas calculadas con datos simulados y una partición estratificada de 800 registros para entrenamiento y 200 para prueba. No estiman el desempeño con ventas reales.</div>', unsafe_allow_html=True)

elif page == "Simulador":
    st.markdown('<div class="notice">Ingresa variables disponibles antes del periodo que quieres estimar. El resultado es orientativo y no genera una orden de compra.</div>', unsafe_allow_html=True)
    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
    with st.form("predict_form"):
        f1, f2, f3 = st.columns(3, gap="large")
        with f1:
            st.markdown("**Producto y precio**")
            category = st.selectbox("Categoría", sorted(df.categoria.unique()))
            price = st.number_input("Precio (S/)", min_value=0.1, max_value=500.0, value=8.50, step=0.5)
            promo = st.selectbox("Promoción activa", [0, 1], format_func=lambda x: "Sí" if x else "No")
        with f2:
            st.markdown("**Calendario y stock**")
            day = st.selectbox("Día de semana", list(range(7)), format_func=lambda d: ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"][d])
            month = st.slider("Mes", 1, 12, 6)
            stock = st.number_input("Stock disponible", min_value=0, max_value=10000, value=40, step=5)
        with f3:
            st.markdown("**Ventas recientes**")
            d1 = st.number_input("Ventas hace 1 día", min_value=0, max_value=1000, value=18)
            d2 = st.number_input("Ventas hace 2 días", min_value=0, max_value=1000, value=20)
            d3 = st.number_input("Ventas hace 3 días", min_value=0, max_value=1000, value=17)
            avg = st.number_input("Promedio de los últimos 7 días", min_value=0.0, max_value=1000.0, value=19.0, step=0.5)
        submitted = st.form_submit_button("Predecir demanda", type="primary", width="stretch")
    if submitted:
        sample = pd.DataFrame([{"categoria": category, "precio_soles": price, "dia_semana": day,
            "mes": month, "promocion_activa": promo, "stock_disponible": stock,
            "ventas_dia_1": d1, "ventas_dia_2": d2, "ventas_dia_3": d3,
            "promedio_ventas_7d": avg}], columns=features)
        prediction = model.predict(sample)[0]
        probabilities = dict(zip(model.classes_, model.predict_proba(sample)[0]))
        labels = {"Alta": ("Demanda alta", "Revisar cobertura y reposición con mayor frecuencia."),
                  "Media": ("Demanda media", "Mantener seguimiento regular y ajustar el abastecimiento con ventas recientes."),
                  "Baja": ("Demanda baja", "Revisar rotación y evitar sobreabastecimiento.")}
        st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
        result, detail = st.columns([1, 1.4], gap="medium")
        with result:
            with st.container(border=True):
                section_heading("Resultado estimado", "Clasificación del árbol para las variables ingresadas")
                st.markdown(f'<div style="font-size:1.8rem;font-weight:700;letter-spacing:-.04em;margin:14px 0 6px">{labels[prediction][0]}</div><div class="muted">{labels[prediction][1]}</div>', unsafe_allow_html=True)
        with detail:
            with st.container(border=True):
                section_heading("Probabilidades por nivel", "Estimaciones del clasificador")
                prob_frame = pd.DataFrame({"Nivel": ["Alta", "Media", "Baja"], "Probabilidad": [probabilities.get(x, 0) for x in ["Alta", "Media", "Baja"]]})
                html_table(prob_frame.assign(Probabilidad=prob_frame["Probabilidad"].map(lambda x: f"{x:.1%}")))

elif page == "Conclusiones":
    ca, cb = st.columns([1.3, 1], gap="medium")
    with ca:
        with st.container(border=True):
            section_heading("Qué demuestra este prototipo", "Del dato simulado a una clasificación explicable")
            st.markdown("""
            El flujo transforma registros de ventas simulados en una señal de demanda **Baja, Media o Alta**. El árbol de decisión es fácil de inspeccionar y permite seguir las reglas que conducen a cada resultado.

            La prueba obtuvo **66.5% de accuracy**. El resultado también muestra una limitación: el nivel Medio fue más difícil de clasificar que los extremos.
            """)
    with cb:
        with st.container(border=True):
            section_heading("Para una validación real", "Requisitos antes de cualquier uso empresarial")
            for num, item in enumerate(["Usar ventas históricas autorizadas y representativas.", "Evaluar por periodos futuros e incorporar estacionalidad y quiebres de stock.", "Comparar errores de faltantes y excedentes con el equipo de inventarios.", "Mantener revisión humana antes de tomar decisiones."], 1):
                st.markdown(f"**0{num}**  {item}")
                if num < 4:
                    st.markdown("---")
    st.markdown('<div class="notice">Este caso académico no afirma que Tiendas MASS tenga actualmente estas deficiencias. Todos los registros y resultados del prototipo son simulados.</div>', unsafe_allow_html=True)
