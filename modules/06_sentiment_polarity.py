"""
Módulo 06 — Análisis de sentimiento y polarización
====================================================
Mide la carga emocional y el nivel de conflictividad discursiva
por partido y fuente (ES/MX). Incluye dos backends:

  LEXICÓN (sin GPU): usa el diccionario AFINN-ES + léxico de intensidad.
    Rápido, reproducible, no requiere torch.

  BETO/RoBERTa (requiere GPU/torch): fine-tuned para sentimiento en español.
    Más preciso para contextos parlamentarios.

El análisis de polarización combina:
  - Sentimiento negativo como proxy de confrontación
  - Densidad de términos adversariales (ataque, amenaza, acusación)
  - Índice de heteroglosia (referencia al discurso del "otro")

Salidas (data/results/):
  - sentimiento_por_intervencion.csv  — puntuación por intervención
  - sentimiento_por_partido.csv       — agregado por partido
  - polarizacion_es_mx.csv            — comparación ES vs MX
  - terminos_conflictivos.csv         — términos más cargados por partido

Uso:
    python modules/06_sentiment_polarity.py
    python modules/06_sentiment_polarity.py --model beto  # requiere torch
"""

import sys
import re
import logging
import argparse
import csv
from pathlib import Path
from collections import defaultdict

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
# LEXICÓN DE POLARIDAD EN ESPAÑOL
# ══════════════════════════════════════════════════════════════════════════════

# Léxico base: términos con valencia positiva (+) o negativa (-)
# Adaptado de AFINN-ES y léxicos de discurso político
LEXICON_BASE = {
    # Positivos
    "acuerdo": 1, "avance": 2, "beneficio": 2, "bien": 1, "bueno": 2,
    "compromiso": 1, "construcción": 1, "cooperación": 2, "democracia": 1,
    "desarrollo": 2, "diálogo": 2, "dignidad": 2, "educación": 1,
    "efectivo": 1, "eficiente": 1, "equidad": 2, "esperanza": 2,
    "exitoso": 2, "fortaleza": 1, "garantía": 1, "justicia": 2,
    "libertad": 2, "logro": 2, "mejora": 2, "oportunidad": 1,
    "paz": 2, "progreso": 2, "protección": 1, "reconocimiento": 1,
    "reforma": 1, "respeto": 2, "seguridad": 1, "solidaridad": 2,
    "transparencia": 2, "unidad": 1,
    # Negativos
    "abuso": -2, "amenaza": -2, "ataque": -2, "autoritarismo": -3,
    "caos": -2, "censura": -2, "corrupción": -3, "crisis": -2,
    "daño": -2, "deficiencia": -1, "delito": -2, "desigualdad": -2,
    "desorden": -2, "destrucción": -3, "deterioro": -2, "discriminación": -2,
    "error": -1, "escándalo": -2, "exclusión": -2, "explotación": -2,
    "falla": -1, "fracaso": -2, "fraude": -3, "gravísimo": -3,
    "ilegal": -2, "impunidad": -3, "inconstitucional": -2, "injusticia": -2,
    "manipulación": -2, "mentira": -2, "negligencia": -2, "opresión": -3,
    "peligro": -2, "pobreza": -2, "problema": -1, "rechazo": -1,
    "represión": -3, "riesgo": -1, "traición": -3, "violación": -2,
    "violencia": -3,
}

# Términos adversariales (ataques al adversario político)
ADVERSARIAL_TERMS = {
    "mentiroso", "corrupto", "traidor", "hipócrita", "irresponsable",
    "incompetente", "fracasado", "vergonzoso", "inaceptable", "deplorable",
    "delincuente", "criminal", "golpista", "fascista", "populista",
    "demagogo", "oportunista", "farsante", "impostor", "dictador",
    "cacique", "lacayo", "vendepatrias", "cínico", "embustero",
}

# Marcadores de heteroglosia adversativa (referencia al discurso del "otro")
HETEROGLOSIA_MARKERS_ES = [
    r"\b(ellos|ustedes|ese partido|esa bancada|la oposición|el gobierno)\b",
    r"\b(dicen|afirman|sostienen|pretenden|quieren hacernos creer)\b",
    r"\b(en vez de|en lugar de|al contrario de|a diferencia de)\b",
]
HETEROGLOSIA_RE_ES = re.compile(
    "|".join(HETEROGLOSIA_MARKERS_ES), re.IGNORECASE
)

# ── Equivalentes en inglés para el corpus US ──────────────────────────────────

LEXICON_EN = {
    # Positives
    "agreement": 1, "progress": 2, "benefit": 2, "good": 1, "great": 2,
    "commitment": 1, "cooperation": 2, "democracy": 1, "development": 2,
    "dialogue": 2, "dignity": 2, "education": 1, "effective": 1, "efficient": 1,
    "equity": 2, "hope": 2, "successful": 2, "strength": 1, "guarantee": 1,
    "justice": 2, "freedom": 2, "liberty": 2, "achievement": 2, "improvement": 2,
    "opportunity": 1, "peace": 2, "protection": 1, "recognition": 1,
    "reform": 1, "respect": 2, "security": 1, "solidarity": 2,
    "transparency": 2, "unity": 1, "bipartisan": 2, "prosperity": 2,
    "innovation": 1, "safety": 1, "support": 1, "solution": 1,
    # Negatives
    "abuse": -2, "threat": -2, "attack": -2, "authoritarianism": -3,
    "chaos": -2, "censorship": -2, "corruption": -3, "crisis": -2,
    "damage": -2, "deficiency": -1, "crime": -2, "inequality": -2,
    "disorder": -2, "destruction": -3, "deterioration": -2, "discrimination": -2,
    "error": -1, "scandal": -2, "exclusion": -2, "exploitation": -2,
    "failure": -2, "fraud": -3, "egregious": -3, "illegal": -2,
    "impunity": -3, "unconstitutional": -2, "injustice": -2,
    "manipulation": -2, "lie": -2, "negligence": -2, "oppression": -3,
    "danger": -2, "poverty": -2, "problem": -1, "rejection": -1,
    "repression": -3, "risk": -1, "betrayal": -3, "violation": -2,
    "violence": -3, "reckless": -2, "radical": -2, "wasteful": -2,
    "harmful": -2, "devastating": -3, "outrageous": -2,
}

ADVERSARIAL_TERMS_EN = {
    "liar", "corrupt", "traitor", "hypocrite", "irresponsible",
    "incompetent", "failed", "shameful", "unacceptable", "deplorable",
    "criminal", "extremist", "fascist", "socialist", "radical",
    "demagogue", "opportunist", "fraud", "dictator", "tyrant",
    "disgraceful", "pathetic", "reckless", "dangerous", "dishonest",
}

HETEROGLOSIA_MARKERS_EN = [
    r"\b(they|them|the other side|my colleagues on the other side|the opposition|the administration)\b",
    r"\b(they claim|they say|they argue|they pretend|they want us to believe)\b",
    r"\b(instead of|rather than|contrary to|as opposed to|unlike)\b",
]
HETEROGLOSIA_RE_EN = re.compile(
    "|".join(HETEROGLOSIA_MARKERS_EN), re.IGNORECASE
)


# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISIS BASADO EN LEXICÓN
# ══════════════════════════════════════════════════════════════════════════════

def compute_sentiment_lexicon(text: str, lang: str = "es") -> dict:
    """
    Calcula puntuación de sentimiento, adversarialidad y heteroglosia.
    Selecciona lexicón según idioma. Devuelve un dict con las métricas.
    """
    if lang == "en":
        words = re.findall(r"\b[a-z]+\b", text.lower())
        lexicon = LEXICON_EN
        adv_terms = ADVERSARIAL_TERMS_EN
        hetero_re = HETEROGLOSIA_RE_EN
    else:
        words = re.findall(r"\b[a-záéíóúüñ]+\b", text.lower())
        lexicon = LEXICON_BASE
        adv_terms = ADVERSARIAL_TERMS
        hetero_re = HETEROGLOSIA_RE_ES

    n = len(words) if words else 1

    # Sentimiento
    sent_scores = [lexicon.get(w, 0) for w in words]
    total_sent = sum(sent_scores)
    sent_norm = round(total_sent / n * 100, 4)  # por 100 palabras

    pos_words = [w for w, s in zip(words, sent_scores) if s > 0]
    neg_words = [w for w, s in zip(words, sent_scores) if s < 0]

    # Adversarialidad
    adv_count = sum(1 for w in words if w in adv_terms)
    adv_density = round(adv_count / n * 1000, 4)  # por 1000 palabras

    # Heteroglosia
    hetero_count = len(hetero_re.findall(text))
    hetero_density = round(hetero_count / n * 1000, 4)

    # Clasificación general
    if sent_norm > 0.5:
        clasificacion = "positivo"
    elif sent_norm < -0.5:
        clasificacion = "negativo"
    else:
        clasificacion = "neutro"

    # Índice de polarización (compuesto)
    polarizacion = round(
        abs(sent_norm) * 0.4 + adv_density * 0.4 + hetero_density * 0.2, 4
    )

    return {
        "sentimiento_score": round(sent_norm, 4),
        "clasificacion": clasificacion,
        "n_palabras_positivas": len(pos_words),
        "n_palabras_negativas": len(neg_words),
        "adversarialidad": adv_density,
        "heteroglosia": hetero_density,
        "polarizacion_index": polarizacion,
        "palabras_negativas_top": ",".join(sorted(set(neg_words))[:5]),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISIS CON BETO/RoBERTa (si torch disponible)
# ══════════════════════════════════════════════════════════════════════════════

def load_transformer_pipeline(model_name: str):
    """Carga pipeline de HuggingFace para análisis de sentimiento."""
    try:
        from transformers import pipeline
        log.info(f"Cargando modelo: {model_name} ...")
        clf = pipeline(
            "text-classification",
            model=model_name,
            truncation=True,
            max_length=512,
            device=-1  # CPU; cambia a 0 para GPU
        )
        log.info("Modelo cargado.")
        return clf
    except Exception as e:
        log.error(f"No se pudo cargar el modelo transformer: {e}")
        log.warning("Usando análisis lexicón como fallback.")
        return None


TRANSFORMER_MODELS = {
    "beto": "nlptown/bert-base-multilingual-uncased-sentiment",
    "roberta": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "pysentimiento": "pysentimiento/robertuito-sentiment-analysis",
}


def compute_sentiment_transformer(text: str, clf) -> dict:
    """Sentimiento con modelo transformer. Complementa al lexicón."""
    try:
        result = clf(text[:512])[0]
        label = result["label"].lower()
        score = result["score"]

        if "pos" in label or label in ("4 stars", "5 stars"):
            sent = score
        elif "neg" in label or label in ("1 star", "2 stars"):
            sent = -score
        else:
            sent = 0.0

        return {"transformer_score": round(sent, 4), "transformer_label": label}
    except Exception:
        return {"transformer_score": 0.0, "transformer_label": "error"}


# ══════════════════════════════════════════════════════════════════════════════
# AGREGACIÓN Y ANÁLISIS
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_by_party(df: pd.DataFrame) -> pd.DataFrame:
    """Estadísticas de sentimiento y polarización por partido."""
    agg = df.groupby(["fuente", "partido"]).agg(
        n=("id", "count"),
        sent_mean=("sentimiento_score", "mean"),
        sent_std=("sentimiento_score", "std"),
        polarizacion_mean=("polarizacion_index", "mean"),
        adversarialidad_mean=("adversarialidad", "mean"),
        prop_negativo=("clasificacion", lambda x: (x == "negativo").mean()),
        prop_positivo=("clasificacion", lambda x: (x == "positivo").mean()),
    ).round(4).reset_index()

    return agg.sort_values("polarizacion_mean", ascending=False)


def top_conflictive_terms_by_party(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """
    Identifica los términos negativos más frecuentes por partido.
    Útil para el análisis crítico del discurso.
    """
    rows = []
    for (fuente, partido), group in df.groupby(["fuente", "partido"]):
        all_neg = ",".join(group["palabras_negativas_top"].dropna()).split(",")
        from collections import Counter
        freq = Counter(t.strip() for t in all_neg if t.strip())
        for term, count in freq.most_common(top_n):
            rows.append({
                "fuente": fuente,
                "partido": partido,
                "termino": term,
                "frecuencia": count
            })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Análisis de sentimiento y polarización")
    parser.add_argument("--model", choices=["lexicon", "beto", "roberta", "pysentimiento"],
                        default=config.SENTIMENT_MODEL)
    parser.add_argument("--sample", type=int, default=None,
                        help="Procesa solo N intervenciones (prueba rápida)")
    args = parser.parse_args()

    # 1. Carga corpus limpio
    clean_path = config.PROCESSED_DIR / "corpus_limpio.csv"
    if not clean_path.exists():
        log.error(f"No existe: {clean_path}")
        log.error("Corre primero: python modules/04_preprocess.py")
        return

    df = pd.read_csv(clean_path, encoding="utf-8-sig")
    if args.sample:
        df = df.sample(min(args.sample, len(df)), random_state=42)
    log.info(f"Analizando {len(df):,} intervenciones con modelo '{args.model}'...")

    # 2. Carga modelo transformer si se pidió
    clf = None
    if args.model != "lexicon":
        model_id = TRANSFORMER_MODELS.get(args.model, args.model)
        clf = load_transformer_pipeline(model_id)

    # 3. Análisis por intervención
    from tqdm import tqdm
    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Analizando", ncols=80):
        text = str(row.get("texto_limpio", ""))
        lang = "en" if row.get("fuente") == "US" else "es"
        metrics = compute_sentiment_lexicon(text, lang=lang)

        if clf:
            trans = compute_sentiment_transformer(text, clf)
            metrics.update(trans)

        metrics["id"] = row["id"]
        results.append(metrics)

    result_df = pd.DataFrame(results)
    df = df.merge(result_df, on="id", how="left")

    # 4. Guarda resultado por intervención
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sent_path = config.RESULTS_DIR / "sentimiento_por_intervencion.csv"
    df.to_csv(sent_path, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8-sig")
    log.info(f"Sentimiento por intervención → {sent_path}")

    # 5. Agregado por partido
    if "partido" in df.columns:
        by_party = aggregate_by_party(df)
        party_path = config.RESULTS_DIR / "sentimiento_por_partido.csv"
        by_party.to_csv(party_path, index=False, encoding="utf-8-sig")
        log.info(f"\nSentimiento por partido → {party_path}")
        print("\n" + by_party.to_string(index=False))

    # 6. Comparación ES vs MX
    es_us = df.groupby("fuente").agg(
        sent_mean=("sentimiento_score", "mean"),
        polarizacion_mean=("polarizacion_index", "mean"),
        adversarialidad_mean=("adversarialidad", "mean"),
        prop_negativo=("clasificacion", lambda x: (x == "negativo").mean()),
    ).round(4)
    es_us.to_csv(config.RESULTS_DIR / "polarizacion_es_us.csv", encoding="utf-8-sig")
    log.info(f"\nComparación por fuente:\n{es_us}")

    # 7. Términos conflictivos por partido
    terms_df = top_conflictive_terms_by_party(df)
    terms_df.to_csv(config.RESULTS_DIR / "terminos_conflictivos.csv",
                    index=False, encoding="utf-8-sig")
    log.info(f"Términos conflictivos → {config.RESULTS_DIR}/terminos_conflictivos.csv")


if __name__ == "__main__":
    main()
