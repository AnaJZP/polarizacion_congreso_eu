"""
Módulo 05 — Topic Modeling (LDA)
=================================
Aplica Latent Dirichlet Allocation al corpus tokenizado para descubrir
los temas dominantes en el discurso parlamentario por fuente y partido.

Salidas (data/results/):
  - topics_global.csv          — temas del corpus completo
  - topics_por_partido.csv     — distribución de temas por partido
  - topics_por_fuente.csv      — comparación ES vs MX
  - matriz_doc_topic.csv       — probabilidad de tema por intervención
  - coherence_report.txt       — reporte de coherencia del modelo

Uso:
    python modules/05_topic_model.py
    python modules/05_topic_model.py --topics 8 --passes 30
"""

import sys
import logging
import argparse
import json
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
# LDA — con gensim (si disponible) o sklearn como fallback
# ══════════════════════════════════════════════════════════════════════════════

def load_lda_backend():
    """Detecta qué librería usar para LDA."""
    try:
        import gensim
        log.info("Usando gensim para LDA (recomendado)")
        return "gensim"
    except ImportError:
        pass
    try:
        from sklearn.decomposition import LatentDirichletAllocation
        log.info("Usando sklearn para LDA (instalado)")
        return "sklearn"
    except ImportError:
        pass
    log.error("Instala gensim o sklearn: pip install gensim  o  pip install scikit-learn")
    return None


# ── Gensim ────────────────────────────────────────────────────────────────────

def run_lda_gensim(tokenized_docs: list[list[str]], num_topics: int,
                   passes: int, random_state: int):
    from gensim import corpora, models
    from gensim.models import CoherenceModel

    log.info("Construyendo diccionario y corpus gensim...")
    dictionary = corpora.Dictionary(tokenized_docs)
    # Filtra términos muy raros o muy comunes
    dictionary.filter_extremes(no_below=5, no_above=0.7, keep_n=20_000)
    bow_corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]

    log.info(f"Entrenando LDA: {num_topics} temas, {passes} iteraciones...")
    lda = models.LdaModel(
        corpus=bow_corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=passes,
        random_state=random_state,
        alpha="auto",
        eta="auto",
        eval_every=None
    )

    # Coherencia
    coherence_model = CoherenceModel(
        model=lda, texts=tokenized_docs,
        dictionary=dictionary, coherence="c_v"
    )
    coherence = coherence_model.get_coherence()
    log.info(f"Coherencia del modelo (c_v): {coherence:.4f}")

    # Extrae temas con sus términos
    topics = []
    for i in range(num_topics):
        terms = lda.show_topic(i, topn=15)
        topics.append({
            "topic_id": i,
            "terms": [t for t, _ in terms],
            "weights": [round(w, 4) for _, w in terms],
            "label": f"Tema {i+1}: {', '.join([t for t, _ in terms[:4]])}"
        })

    # Distribución de temas por documento
    doc_topics = []
    for bow in bow_corpus:
        dist = dict(lda.get_document_topics(bow, minimum_probability=0.0))
        doc_topics.append([dist.get(t, 0.0) for t in range(num_topics)])

    return topics, np.array(doc_topics), coherence


# ── Sklearn ───────────────────────────────────────────────────────────────────

def run_lda_sklearn(tokenized_docs: list[list[str]], num_topics: int,
                    passes: int, random_state: int):
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer

    log.info("Vectorizando corpus con CountVectorizer...")
    texts_joined = [" ".join(doc) for doc in tokenized_docs]
    vectorizer = CountVectorizer(
        max_df=0.7, min_df=5, max_features=20_000
    )
    dtm = vectorizer.fit_transform(texts_joined)
    vocab = vectorizer.get_feature_names_out()

    log.info(f"Entrenando LDA sklearn: {num_topics} temas, {passes} iteraciones...")
    lda = LatentDirichletAllocation(
        n_components=num_topics,
        max_iter=passes,
        random_state=random_state,
        learning_method="batch",
        n_jobs=-1
    )
    doc_topic_matrix = lda.fit_transform(dtm)

    log.info(f"Perplexity: {lda.perplexity(dtm):.2f}")

    # Extrae temas
    topics = []
    for i, component in enumerate(lda.components_):
        top_idx = component.argsort()[::-1][:15]
        terms = [vocab[j] for j in top_idx]
        weights = [round(component[j] / component.sum(), 4) for j in top_idx]
        topics.append({
            "topic_id": i,
            "terms": terms,
            "weights": weights,
            "label": f"Tema {i+1}: {', '.join(terms[:4])}"
        })

    return topics, doc_topic_matrix, None  # sklearn no da coherencia c_v


# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISIS DE RESULTADOS
# ══════════════════════════════════════════════════════════════════════════════

def topic_distribution_by_group(df: pd.DataFrame, doc_topics: np.ndarray,
                                  group_col: str, num_topics: int) -> pd.DataFrame:
    """
    Calcula la distribución promedio de temas por grupo (partido o fuente).
    Útil para comparar qué temas domina cada partido.
    """
    df = df.copy()
    for t in range(num_topics):
        df[f"topic_{t}"] = doc_topics[:, t]

    topic_cols = [f"topic_{t}" for t in range(num_topics)]
    dist = df.groupby(group_col)[topic_cols].mean().round(4)
    dist["tema_dominante"] = dist.idxmax(axis=1).str.replace("topic_", "Tema ")
    return dist.reset_index()


def build_topic_summary(topics: list[dict]) -> pd.DataFrame:
    """Convierte la lista de temas a DataFrame legible."""
    rows = []
    for t in topics:
        rows.append({
            "topic_id": t["topic_id"] + 1,
            "label": t["label"],
            "terminos_top15": " | ".join(t["terms"]),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Topic modeling del corpus parlamentario")
    parser.add_argument("--topics", type=int, default=config.LDA_NUM_TOPICS)
    parser.add_argument("--passes", type=int, default=config.LDA_PASSES)
    parser.add_argument("--backend", choices=["gensim", "sklearn", "auto"],
                        default="auto")
    args = parser.parse_args()

    # 1. Carga corpus tokenizado
    tokens_path = config.PROCESSED_DIR / "corpus_tokens.csv"
    if not tokens_path.exists():
        log.error(f"No existe: {tokens_path}")
        log.error("Corre primero: python modules/04_preprocess.py")
        return

    df = pd.read_csv(tokens_path, encoding="utf-8-sig")
    df = df.dropna(subset=["tokens"])
    log.info(f"Corpus cargado: {len(df):,} intervenciones")

    # corpus_tokens.csv ya tiene fuente, partido y año.
    # Solo cargar de corpus_limpio si alguna columna falta.
    needed = {"fuente", "partido", "año"}
    missing = needed - set(df.columns)
    if missing:
        clean_path = config.PROCESSED_DIR / "corpus_limpio.csv"
        meta = pd.read_csv(clean_path, encoding="utf-8-sig")[["id"] + list(missing)]
        df = df.merge(meta, on="id", how="left")

    # 2. Tokenized docs
    tokenized_docs = [row.split() for row in df["tokens"]]

    # 3. Backend
    backend = args.backend
    if backend == "auto":
        backend = load_lda_backend()
    if not backend:
        return

    # 4. Entrena LDA
    if backend == "gensim":
        topics, doc_topics, coherence = run_lda_gensim(
            tokenized_docs, args.topics, args.passes, config.LDA_RANDOM_STATE
        )
    else:
        topics, doc_topics, coherence = run_lda_sklearn(
            tokenized_docs, args.topics, args.passes, config.LDA_RANDOM_STATE
        )

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 5. Tabla de temas
    topic_df = build_topic_summary(topics)
    topics_path = config.RESULTS_DIR / "topics_global.csv"
    topic_df.to_csv(topics_path, index=False, encoding="utf-8-sig")
    log.info(f"\nTemas globales → {topics_path}")
    print("\n" + topic_df.to_string(index=False))

    # 6. Distribución por partido
    if "partido" in df.columns:
        by_party = topic_distribution_by_group(df, doc_topics, "partido", args.topics)
        by_party.to_csv(config.RESULTS_DIR / "topics_por_partido.csv",
                        index=False, encoding="utf-8-sig")
        log.info(f"Distribución por partido → {config.RESULTS_DIR}/topics_por_partido.csv")

    # 7. Distribución por fuente (ES vs MX)
    if "fuente" in df.columns:
        by_source = topic_distribution_by_group(df, doc_topics, "fuente", args.topics)
        by_source.to_csv(config.RESULTS_DIR / "topics_por_fuente.csv",
                         index=False, encoding="utf-8-sig")
        log.info(f"Distribución por fuente → {config.RESULTS_DIR}/topics_por_fuente.csv")

    # 8. Matriz doc-topic
    doc_topic_df = pd.DataFrame(
        doc_topics,
        columns=[f"topic_{i+1}" for i in range(args.topics)]
    )
    doc_topic_df.insert(0, "id", df["id"].values)
    doc_topic_df["tema_dominante"] = doc_topics.argmax(axis=1) + 1
    doc_topic_df.to_csv(config.RESULTS_DIR / "matriz_doc_topic.csv",
                        index=False, encoding="utf-8-sig")

    # 9. Reporte de coherencia
    report_path = config.RESULTS_DIR / "coherence_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Modelo LDA — Reporte de coherencia\n")
        f.write(f"Backend: {backend}\n")
        f.write(f"Número de temas: {args.topics}\n")
        f.write(f"Iteraciones: {args.passes}\n")
        if coherence:
            f.write(f"Coherencia c_v: {coherence:.4f}\n")
        f.write("\nTemas identificados:\n")
        for t in topics:
            f.write(f"\n{t['label']}\n")
            f.write(f"  Términos: {', '.join(t['terms'])}\n")
    log.info(f"Reporte → {report_path}")


if __name__ == "__main__":
    main()
