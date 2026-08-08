"""
Módulo 07 — Exportación de resultados para el artículo
=======================================================
Genera las tablas, figuras y estadísticas en el formato
requerido para incluirlas en el artículo de Universitas.

Produce:
  - Tablas en CSV y formato LaTeX/Markdown
  - Estadísticas descriptivas del corpus (Tabla 1)
  - Distribución de temas por partido (Tabla 2)
  - Comparativa de polarización ES vs MX (Tabla 3)
  - Figura: heatmap de temas por partido (PNG)
  - Figura: distribución de sentimiento (PNG)
  - Reporte de metodología (Markdown) — sección "Materiales y método"

Uso:
    python modules/07_export_results.py
"""

import sys
import logging
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# TABLAS PARA EL ARTÍCULO
# ══════════════════════════════════════════════════════════════════════════════

def tabla1_corpus_descriptivo() -> pd.DataFrame | None:
    """Tabla 1: Descripción del corpus (para sección Metodología)."""
    clean_path = config.PROCESSED_DIR / "corpus_limpio.csv"
    if not clean_path.exists():
        log.warning(f"No existe {clean_path}")
        return None

    df = pd.read_csv(clean_path, encoding="utf-8-sig")

    tabla = df.groupby(["fuente"]).agg(
        N_intervenciones=("id", "count"),
        N_partidos=("partido", "nunique"),
        N_oradores=("orador", "nunique"),
        Palabras_total=("num_palabras", "sum"),
        Palabras_media=("num_palabras", "mean"),
        Palabras_sd=("num_palabras", "std"),
        Periodo=("año", lambda x: f"{x.min()}–{x.max()}")
    ).round({"Palabras_media": 0, "Palabras_sd": 0})

    tabla.index = ["España (ParlaMint-ES)" if i == "ES" else "EE.UU. (Congressional Record)"
                   for i in tabla.index]
    tabla.index.name = "Corpus"
    return tabla.reset_index()


def tabla2_temas_por_partido() -> pd.DataFrame | None:
    """Tabla 2: Distribución de temas dominantes por partido."""
    path = config.RESULTS_DIR / "topics_por_partido.csv"
    if not path.exists():
        log.warning(f"No existe {path} — corre módulo 05 primero")
        return None

    df = pd.read_csv(path, encoding="utf-8-sig")

    # Selecciona columnas de partido, tema dominante y los 3 temas con mayor peso
    topic_cols = [c for c in df.columns if c.startswith("topic_")]
    df["Tema dominante"] = df[topic_cols].idxmax(axis=1).str.replace("topic_", "T")
    df["Peso dominante"] = df[topic_cols].max(axis=1).round(3)

    # Solo muestra las columnas más relevantes
    cols = ["partido", "Tema dominante", "Peso dominante"] + topic_cols[:5]
    return df[cols].sort_values("Peso dominante", ascending=False)


def tabla3_polarizacion_comparativa() -> pd.DataFrame | None:
    """Tabla 3: Índice de polarización comparativo ES vs MX."""
    path = config.RESULTS_DIR / "sentimiento_por_partido.csv"
    if not path.exists():
        log.warning(f"No existe {path} — corre módulo 06 primero")
        return None

    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.rename(columns={
        "fuente": "País",
        "partido": "Partido",
        "n": "N intervenciones",
        "sent_mean": "Sentimiento medio",
        "polarizacion_mean": "Índice polarización",
        "adversarialidad_mean": "Adversarialidad",
        "prop_negativo": "% discurso negativo",
        "prop_positivo": "% discurso positivo",
    })
    df["País"] = df["País"].map({"ES": "España", "US": "EE.UU.", "MX": "México"})
    df["% discurso negativo"] = (df["% discurso negativo"] * 100).round(1)
    df["% discurso positivo"] = (df["% discurso positivo"] * 100).round(1)
    return df.sort_values(["País", "Índice polarización"], ascending=[True, False])


# ══════════════════════════════════════════════════════════════════════════════
# FIGURAS
# ══════════════════════════════════════════════════════════════════════════════

def figura_heatmap_temas(tabla: pd.DataFrame, out_path: Path):
    """Heatmap de distribución de temas por partido."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        log.warning("matplotlib/seaborn no disponibles: pip install matplotlib seaborn")
        return

    topic_cols = [c for c in tabla.columns if c.startswith("topic_")]
    if not topic_cols:
        return

    pivot = tabla.set_index("partido")[topic_cols]
    pivot.columns = [f"T{i+1}" for i in range(len(topic_cols))]

    fig, ax = plt.subplots(figsize=(12, max(4, len(pivot) * 0.5 + 1)))
    sns.heatmap(
        pivot, ax=ax, cmap="YlOrRd", annot=True, fmt=".2f",
        linewidths=0.3, cbar_kws={"label": "Proporción"}
    )
    ax.set_title("Distribución de temas por partido político", fontsize=13, pad=12)
    ax.set_xlabel("Tema")
    ax.set_ylabel("Partido")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    log.info(f"Heatmap guardado: {out_path}")


def figura_sentimiento(df_sent: pd.DataFrame, out_path: Path):
    """Distribución de sentimiento por fuente y partido."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib no disponible: pip install matplotlib")
        return

    if "sentimiento_score" not in df_sent.columns:
        return

    fuentes = df_sent["fuente"].unique()
    fig, axes = plt.subplots(1, len(fuentes), figsize=(7 * len(fuentes), 5), sharey=False)
    if len(fuentes) == 1:
        axes = [axes]

    for ax, fuente in zip(axes, fuentes):
        sub = df_sent[df_sent["fuente"] == fuente]
        label_map = {"ES": "España (ParlaMint)", "US": "EE.UU. (Congressional Record)"}
        sub.groupby("partido")["sentimiento_score"].mean().sort_values().plot(
            kind="barh", ax=ax, color="#d73027", edgecolor="white"
        )
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(label_map.get(fuente, fuente), fontsize=12)
        ax.set_xlabel("Sentimiento medio (por 100 palabras)")
        ax.set_ylabel("Partido")

    fig.suptitle("Índice de sentimiento por partido político", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    log.info(f"Figura sentimiento guardada: {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# REPORTE DE METODOLOGÍA
# ══════════════════════════════════════════════════════════════════════════════

def generate_methodology_report(t1: pd.DataFrame | None, out_path: Path):
    """
    Genera un borrador de la sección 'Materiales y método' en Markdown.
    Adaptado a los requisitos de Universitas (estructura IMRDC).
    """
    corpus_es = corpus_us = n_total = "N/D"
    if t1 is not None:
        try:
            es_row = t1[t1["Corpus"].str.contains("España")]
            us_row = t1[t1["Corpus"].str.contains("EE.UU")]
            corpus_es = f"{int(es_row['N_intervenciones'].values[0]):,}" if len(es_row) else "N/D"
            corpus_us = f"{int(us_row['N_intervenciones'].values[0]):,}" if len(us_row) else "N/D"
            n_total = f"{int(t1['N_intervenciones'].sum()):,}"
        except Exception:
            pass

    report = f"""# Sección: Materiales y método
*(Borrador generado automáticamente — revisar y adaptar)*

## Corpus y fuentes de datos

El estudio se basa en un corpus bilingüe de discurso parlamentario
compuesto por dos fuentes complementarias:

**Corpus España (ParlaMint-ES):** Se utilizaron los datos del proyecto ParlaMint 5.0
(Erjavec et al., 2023), que contiene transcripciones anotadas de los debates del
Congreso de los Diputados de España para el período 2021-2023.
El corpus incluye metadatos de orador (nombre, partido, género) codificados
en formato TEI-XML (Text Encoding Initiative), y fue descargado desde el repositorio
CLARIN (https://www.clarin.si/repository/xmlui/handle/11356/2004).
Del corpus total se extrajeron {corpus_es} intervenciones.

**Corpus EE.UU. (Congressional Record):** Se descargaron y procesaron los registros
del Congressional Record del Congreso 119 (2025, Volumen 171) vía la API
oficial de congress.gov. Se extrajeron discursos de las secciones House y Senate,
mapeando cada orador a su partido (Democrat/Republican) usando el dataset
unitedstates/congress-legislators.
Se obtuvieron {corpus_us} intervenciones con información de partido político.

El corpus combinado asciende a {n_total} intervenciones, lo que permite
un análisis comparativo de las dinámicas discursivas en ambos contextos parlamentarios.

## Procedimiento de análisis

El procesamiento siguió un pipeline modular con las siguientes etapas:

1. **Extracción y normalización**: Los textos fueron extraídos de formato XML (ES)
   y HTML (US), eliminando encabezados institucionales, marcas de sesión y ruido.
   Se filtraron intervenciones con menos de {config.MIN_TOKENS} palabras.

2. **Preprocesamiento lingüístico**: Los textos fueron lematizados con spaCy
   (`{config.SPACY_MODEL}` para español, `{config.SPACY_MODEL_EN}` para inglés),
   eliminando stopwords bilingües y términos parlamentarios no informativos.

3. **Modelado de tópicos (LDA)**: Se aplicó Latent Dirichlet Allocation
   con {config.LDA_NUM_TOPICS} temas y {config.LDA_PASSES} iteraciones,
   evaluando la coherencia del modelo mediante la métrica c_v (Röder et al., 2015).

4. **Análisis de sentimiento y polarización**: Se empleó un enfoque de lexicón
   adaptado al discurso político (AFINN-ES), complementado con indicadores de
   adversarialidad discursiva y heteroglosia adversativa (van Dijk, 2003).

## Referencias metodológicas clave

- Erjavec, T. et al. (2023). The ParlaMint corpora of parliamentary proceedings.
  *Language Resources and Evaluation*, 57, 415–448. https://doi.org/10.1007/s10579-021-09574-0
- van Dijk, T. A. (2003). *Ideología y discurso*. Ariel.
- Röder, M. et al. (2015). Exploring the Space of Topic Coherence Measures.
  *Proceedings of WSDM 2015*, 399–408. https://doi.org/10.1145/2684822.2685324
- Fairclough, N. (2003). *Analysing Discourse: Textual Analysis for Social Research*. Routledge.
"""

    out_path.write_text(report, encoding="utf-8")
    log.info(f"Borrador metodología → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Tabla 1 — Descripción del corpus
    log.info("Generando Tabla 1: Descripción del corpus...")
    t1 = tabla1_corpus_descriptivo()
    if t1 is not None:
        t1.to_csv(config.RESULTS_DIR / "tabla1_corpus.csv", index=False, encoding="utf-8-sig")
        log.info(f"\nTabla 1:\n{t1.to_string(index=False)}")

    # 2. Tabla 2 — Temas por partido
    log.info("\nGenerando Tabla 2: Temas por partido...")
    t2 = tabla2_temas_por_partido()
    if t2 is not None:
        t2.to_csv(config.RESULTS_DIR / "tabla2_temas_partido.csv", index=False, encoding="utf-8-sig")
        log.info(f"\nTabla 2 (primeras filas):\n{t2.head(10).to_string(index=False)}")
        figura_heatmap_temas(
            pd.read_csv(config.RESULTS_DIR / "topics_por_partido.csv"),
            config.RESULTS_DIR / "figura1_heatmap_temas.png"
        )

    # 3. Tabla 3 — Polarización ES vs MX
    log.info("\nGenerando Tabla 3: Polarización comparativa...")
    t3 = tabla3_polarizacion_comparativa()
    if t3 is not None:
        t3.to_csv(config.RESULTS_DIR / "tabla3_polarizacion.csv", index=False, encoding="utf-8-sig")
        log.info(f"\nTabla 3:\n{t3.to_string(index=False)}")

    # 4. Figura de sentimiento
    sent_path = config.RESULTS_DIR / "sentimiento_por_intervencion.csv"
    if sent_path.exists():
        df_sent = pd.read_csv(sent_path, encoding="utf-8-sig")
        figura_sentimiento(df_sent, config.RESULTS_DIR / "figura2_sentimiento.png")

    # 5. Reporte de metodología
    log.info("\nGenerando borrador de sección metodológica...")
    generate_methodology_report(t1, config.RESULTS_DIR / "metodologia_borrador.md")

    log.info(f"\n── Exportación completa ─────────────────")
    log.info(f"Todos los archivos en: {config.RESULTS_DIR}")
    for f in sorted(config.RESULTS_DIR.iterdir()):
        log.info(f"  {f.name}")


if __name__ == "__main__":
    main()
