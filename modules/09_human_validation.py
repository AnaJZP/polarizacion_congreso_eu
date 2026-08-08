#!/usr/bin/env python3
"""
09_llm_validation.py — Validación LLM-as-Judge del sistema léxico
==================================================================
Usa modelos de lenguaje como "jueces" para validar las clasificaciones
del análisis léxico (sentimiento, adversarialidad, heteroglosia).

Transparencia: este enfoque sustituye la validación humana por razones
de tiempo. Se reporta con total transparencia en el manuscrito.

Modo 1 (default):  genera muestra + clasifica con LLM + calcula métricas
Modo 2 (--only-sample): solo genera la muestra sin clasificar

Uso:
    python modules/09_llm_validation.py
    python modules/09_llm_validation.py --sample-size 250
    python modules/09_llm_validation.py --only-sample
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "robustness"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# GENERATE STRATIFIED SAMPLE
# ══════════════════════════════════════════════════════════════════════════════

def generate_sample(sample_size=250):
    """Genera muestra estratificada de intervenciones para validación."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sent_path = RESULTS_DIR / "sentimiento_por_intervencion.csv"
    log.info(f"Cargando {sent_path}...")
    df = pd.read_csv(sent_path, encoding="utf-8-sig", low_memory=False)
    log.info(f"  Total intervenciones: {len(df):,}")

    # Chamber info
    uni_path = PROCESSED_DIR / "corpus_unificado.csv"
    if uni_path.exists():
        uni = pd.read_csv(uni_path, encoding="utf-8-sig", usecols=["id", "legislatura"])
        df = df.merge(uni, on="id", how="left")
        df["chamber"] = df["legislatura"].apply(
            lambda x: "Senate" if "Senate" in str(x) else "House"
        )
    else:
        df["chamber"] = "Unknown"

    # Filter Dem + Rep
    df_dr = df[df["partido"].isin(["Democrat", "Republican"])].copy()
    n_per_party = sample_size // 2

    samples = []
    for party in ["Democrat", "Republican"]:
        party_df = df_dr[df_dr["partido"] == party]
        chamber_props = party_df["chamber"].value_counts(normalize=True)
        for chamber, prop in chamber_props.items():
            n_ch = max(1, round(n_per_party * prop))
            pool = party_df[party_df["chamber"] == chamber]
            sampled = pool.sample(n=min(n_ch, len(pool)), random_state=42)
            samples.append(sampled)

    sample_df = pd.concat(samples, ignore_index=True)
    if len(sample_df) > sample_size:
        sample_df = sample_df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    log.info(f"  Muestra: {len(sample_df)} ({(sample_df['partido']=='Democrat').sum()} Dem, "
             f"{(sample_df['partido']=='Republican').sum()} Rep)")

    # Build output DataFrame
    out = pd.DataFrame({
        "id": sample_df["id"],
        "party": sample_df["partido"],
        "chamber": sample_df["chamber"],
        "date": sample_df["fecha"],
        "speaker": sample_df["orador"],
        "word_count": sample_df["num_palabras"],
        "texto_limpio": sample_df["texto_limpio"],
        "alg_sentimiento_score": sample_df["sentimiento_score"],
        "alg_clasificacion": sample_df["clasificacion"],
        "alg_adversarialidad": sample_df["adversarialidad"],
        "alg_heteroglosia": sample_df["heteroglosia"],
        "alg_polarizacion_index": sample_df["polarizacion_index"],
    })

    csv_path = OUTPUT_DIR / "21_llm_validation_sample.csv"
    out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log.info(f"  Muestra guardada: {csv_path}")
    return out


# ══════════════════════════════════════════════════════════════════════════════
# LLM-AS-JUDGE CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def load_sentiment_model():
    """Carga modelo de sentimiento para inglés."""
    from transformers import pipeline
    log.info("Cargando modelo de sentimiento (cardiffnlp/twitter-roberta-base-sentiment-latest)...")
    try:
        clf = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            truncation=True,
            max_length=512,
            device=-1,
        )
        log.info("  ✓ Modelo de sentimiento cargado")
        return clf
    except Exception as e:
        log.warning(f"  Modelo principal no disponible ({e}), probando alternativa...")
        try:
            clf = pipeline(
                "sentiment-analysis",
                model="nlptown/bert-base-multilingual-uncased-sentiment",
                truncation=True,
                max_length=512,
                device=-1,
            )
            log.info("  ✓ Modelo alternativo cargado (nlptown)")
            return clf
        except Exception as e2:
            log.error(f"  No se pudo cargar ningún modelo de sentimiento: {e2}")
            return None


def load_zero_shot_model():
    """Carga modelo zero-shot para adversarialidad y heteroglosia."""
    from transformers import pipeline
    log.info("Cargando modelo zero-shot (MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli)...")
    try:
        clf = pipeline(
            "zero-shot-classification",
            model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            device=-1,
        )
        log.info("  ✓ Modelo zero-shot cargado")
        return clf
    except Exception as e:
        log.warning(f"  DeBERTa no disponible ({e}), probando BART...")
        try:
            clf = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1,
            )
            log.info("  ✓ Modelo BART cargado")
            return clf
        except Exception as e2:
            log.error(f"  No se pudo cargar modelo zero-shot: {e2}")
            return None


def classify_sentiment_llm(text, clf):
    """Clasifica sentimiento con modelo transformer. Returns -1, 0, +1."""
    if not isinstance(text, str) or len(text.strip()) < 10:
        return 0
    try:
        result = clf(text[:512])[0]
        label = result["label"].lower()
        score = result["score"]

        # cardiffnlp model labels: negative, neutral, positive
        if "positive" in label or "pos" in label:
            return 1
        elif "negative" in label or "neg" in label:
            return -1
        elif "neutral" in label or "neu" in label:
            return 0
        # nlptown model: 1-5 stars
        elif label in ("4 stars", "5 stars"):
            return 1
        elif label in ("1 star", "2 stars"):
            return -1
        else:
            return 0
    except Exception:
        return 0


def classify_adversariality_llm(text, clf):
    """Clasifica adversarialidad con zero-shot. Returns 0 or 1."""
    if not isinstance(text, str) or len(text.strip()) < 10:
        return 0
    try:
        result = clf(
            text[:512],
            candidate_labels=[
                "political attack or accusation against opponents",
                "neutral informative or procedural speech"
            ],
            hypothesis_template="This text is a {}."
        )
        # If "political attack" is the top label, adversariality is present
        if "attack" in result["labels"][0].lower() and result["scores"][0] > 0.5:
            return 1
        return 0
    except Exception:
        return 0


def classify_heteroglossia_llm(text, clf):
    """Clasifica heteroglosia adversativa con zero-shot. Returns 0 or 1."""
    if not isinstance(text, str) or len(text.strip()) < 10:
        return 0
    try:
        result = clf(
            text[:512],
            candidate_labels=[
                "references or quotes what political opponents say or believe",
                "speaks only from own perspective without referencing opponents"
            ],
            hypothesis_template="This speaker {}."
        )
        if "opponents" in result["labels"][0].lower() and "references" in result["labels"][0].lower() and result["scores"][0] > 0.5:
            return 1
        return 0
    except Exception:
        return 0


def run_llm_classification(df):
    """Ejecuta clasificación LLM sobre la muestra."""
    try:
        from transformers import pipeline as _  # noqa: F401
    except ImportError:
        log.error("Se requiere: pip install transformers torch")
        log.error("Instalando automáticamente...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "transformers", "torch", "--quiet"])
        from transformers import pipeline as _  # noqa: F401

    # Load models
    sent_clf = load_sentiment_model()
    zs_clf = load_zero_shot_model()

    if sent_clf is None and zs_clf is None:
        log.error("No se pudo cargar ningún modelo. Abortando.")
        return df

    n = len(df)
    llm_sentiment = []
    llm_adversariality = []
    llm_heteroglossia = []

    log.info(f"\nClasificando {n} intervenciones con LLM...")
    t0 = time.time()

    for i, row in df.iterrows():
        text = str(row.get("texto_limpio", ""))

        # Sentiment
        if sent_clf:
            s = classify_sentiment_llm(text, sent_clf)
        else:
            s = 0
        llm_sentiment.append(s)

        # Adversariality
        if zs_clf:
            a = classify_adversariality_llm(text, zs_clf)
        else:
            a = 0
        llm_adversariality.append(a)

        # Heteroglossia
        if zs_clf:
            h = classify_heteroglossia_llm(text, zs_clf)
        else:
            h = 0
        llm_heteroglossia.append(h)

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remaining = (n - i - 1) / rate if rate > 0 else 0
            log.info(f"  [{i+1}/{n}] — {elapsed:.0f}s transcurridos, ~{remaining:.0f}s restantes")

    df["llm_sentiment"] = llm_sentiment
    df["llm_adversariality"] = llm_adversariality
    df["llm_heteroglossia"] = llm_heteroglossia

    elapsed = time.time() - t0
    log.info(f"  ✓ Clasificación completada en {elapsed:.1f}s")

    # Record model info
    model_info = {
        "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "zeroshot_model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "approach": "LLM-as-Judge (automated validation)",
        "note": "Reported with full transparency; not human validation",
    }
    info_path = OUTPUT_DIR / "21_llm_model_info.txt"
    with open(info_path, "w", encoding="utf-8") as f:
        for k, v in model_info.items():
            f.write(f"{k}: {v}\n")
    log.info(f"  Info del modelo: {info_path}")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════

def _binary_metrics(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = tp + tn + fp + fn
    accuracy = (tp + tn) / n if n > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def _multiclass_metrics(y_true, y_pred, labels):
    n = len(y_true)
    accuracy = (y_true == y_pred).mean() if n > 0 else 0
    f1s = []
    for label in labels:
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0
        f1s.append(f)
    macro_f1 = np.mean(f1s) if f1s else 0
    return {"accuracy": round(accuracy, 4), "f1_macro": round(macro_f1, 4), "n": n}


def compute_validation_metrics(df):
    """Calcula métricas de acuerdo entre léxico y LLM."""
    results = []

    # --- Adversariality ---
    alg_adv = (df["alg_adversarialidad"] > 0).astype(int)
    llm_adv = df["llm_adversariality"].astype(int)
    m = _binary_metrics(llm_adv, alg_adv)
    m["variable"] = "adversariality"
    m["comparison"] = "lexicon_vs_llm"
    results.append(m)
    log.info(f"  Adversarialidad — Acc: {m['accuracy']}, Prec: {m['precision']}, "
             f"Rec: {m['recall']}, F1: {m['f1']}")

    # --- Heteroglossia ---
    alg_het = (df["alg_heteroglosia"] > 0).astype(int)
    llm_het = df["llm_heteroglossia"].astype(int)
    m = _binary_metrics(llm_het, alg_het)
    m["variable"] = "heteroglossia"
    m["comparison"] = "lexicon_vs_llm"
    results.append(m)
    log.info(f"  Heteroglosia   — Acc: {m['accuracy']}, Prec: {m['precision']}, "
             f"Rec: {m['recall']}, F1: {m['f1']}")

    # --- Sentiment ---
    sent_map = {"negativo": -1, "neutro": 0, "positivo": 1}
    alg_sent = df["alg_clasificacion"].map(sent_map).fillna(0).astype(int)
    llm_sent = df["llm_sentiment"].astype(int)
    m = _multiclass_metrics(llm_sent, alg_sent, labels=[-1, 0, 1])
    m["variable"] = "sentiment"
    m["comparison"] = "lexicon_vs_llm"
    m["precision"] = np.nan
    m["recall"] = np.nan
    m["f1"] = m.pop("f1_macro")
    results.append(m)
    log.info(f"  Sentimiento    — Acc: {m['accuracy']}, Macro-F1: {m['f1']}")

    # Confusion matrix
    print("\n  Matriz de confusión (sentimiento):")
    print("  Filas = LLM, Columnas = léxico")
    ct = pd.crosstab(
        llm_sent.rename("LLM"),
        alg_sent.rename("Léxico"),
        margins=True,
    )
    print(ct.to_string())

    # Save
    cols = ["variable", "comparison", "accuracy", "precision", "recall", "f1", "n"]
    out_df = pd.DataFrame(results)[cols]
    out_path = OUTPUT_DIR / "23_lexicon_vs_llm.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info(f"\n  Métricas guardadas: {out_path}")

    # Save classified sample
    sample_path = OUTPUT_DIR / "21_llm_validation_classified.csv"
    df.to_csv(sample_path, index=False, encoding="utf-8-sig")
    log.info(f"  Muestra clasificada: {sample_path}")

    print("\n" + "=" * 70)
    print("  RESULTADOS: VALIDACIÓN LÉXICO VS. LLM-AS-JUDGE")
    print("=" * 70)
    print(out_df.to_string(index=False))
    print("\n  Nota: Este análisis fue realizado con modelos de lenguaje")
    print("  como jueces automatizados, NO con codificación humana.")
    print("  Se reporta con total transparencia en el manuscrito.")
    print("=" * 70)

    return out_df


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Validación LLM-as-Judge del sistema léxico"
    )
    parser.add_argument(
        "--sample-size", type=int, default=250,
        help="Tamaño de la muestra estratificada (default: 250)"
    )
    parser.add_argument(
        "--only-sample", action="store_true",
        help="Solo genera la muestra sin clasificar con LLM"
    )
    args = parser.parse_args()

    # Step 1: Generate sample
    sample_df = generate_sample(sample_size=args.sample_size)

    if args.only_sample:
        log.info("Modo --only-sample: muestra generada. Saliendo.")
        return

    # Step 2: LLM classification
    classified_df = run_llm_classification(sample_df)

    # Step 3: Compute metrics
    compute_validation_metrics(classified_df)


if __name__ == "__main__":
    main()
