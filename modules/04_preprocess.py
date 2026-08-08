"""
Módulo 04 — Preprocesamiento y normalización
============================================
Lee el corpus unificado y produce versiones limpias para análisis:
  - Limpieza de texto (ruido, caracteres, OCR errors)
  - Tokenización y lematización (spaCy si disponible, regex como fallback)
  - Eliminación de stopwords (incluyendo stopwords parlamentarias)
  - Generación de corpus para LDA (bolsa de palabras)
  - Estadísticas descriptivas del corpus

Salidas (data/processed/):
  - corpus_limpio.csv      — texto limpio (para modelos de lenguaje)
  - corpus_tokens.csv      — texto lematizado (para topic modeling / TF-IDF)
  - estadisticas.csv       — métricas descriptivas por fuente y partido
  - vocabulario.txt        — vocabulario del corpus (frecuencias)

Uso:
    python modules/04_preprocess.py
    python modules/04_preprocess.py --no-spacy  # usa regex en lugar de spaCy
"""

import sys
import re
import logging
import argparse
import csv
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# LIMPIEZA DE TEXTO
# ══════════════════════════════════════════════════════════════════════════════

# Ruido típico de PDFs y transcripciones parlamentarias
NOISE_PATTERNS = [
    (r"\f",                          " "),   # form feed
    (r"\r\n|\r",                     "\n"),  # normaliza saltos
    (r"\n{3,}",                      "\n\n"),
    (r"\.{4,}",                      ""),    # puntos suspensivos largos
    (r"[-─]{5,}",                    ""),    # líneas divisoras
    (r"\b\d+\b",                     " "),   # números aislados (pág., artículos)
    (r"\[\s*\d+\s*\]",               ""),    # referencias [1], [23]
    (r"\(Aplausos\.?\)",             ""),    # marcas de sesión
    (r"\(Risas\.?\)",                ""),
    (r"\(Murmullos\.?\)",            ""),
    (r"\(Interrupción\.?\)",         ""),
    (r"\(Comentarios\s+de[^)]*\)",   ""),
    (r"Gaceta\s+Parlamentaria[^\n]*",""),    # encabezados Gaceta
    (r"www\.\S+",                    ""),    # URLs
    (r"https?://\S+",               ""),
    (r"[^\w\sáéíóúüñÁÉÍÓÚÜÑ¿?¡!.,;:\"'()\-]", " "),  # otros símbolos
    (r"\s{2,}",                      " "),   # espacios múltiples
]

COMPILED_NOISE = [(re.compile(p, re.IGNORECASE), r) for p, r in NOISE_PATTERNS]


def clean_text(text: str) -> str:
    """Aplica limpieza básica de ruido a un texto."""
    for pattern, replacement in COMPILED_NOISE:
        text = pattern.sub(replacement, text)
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# TOKENIZACIÓN — con spaCy o fallback regex
# ══════════════════════════════════════════════════════════════════════════════

# Stopwords base en español
STOPWORDS_ES = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante", "e",
    "el", "ella", "ellas", "ellos", "en", "entre", "era", "erais", "eran",
    "eras", "eres", "es", "esa", "esas", "ese", "eso", "esos", "esta", "estas",
    "este", "esto", "estos", "fue", "fueron", "fui", "fuimos", "ha", "han",
    "has", "hasta", "hay", "he", "hemos", "hubo", "la", "las", "le", "les",
    "lo", "los", "mas", "me", "mi", "mis", "mucho", "muchos", "muy", "más",
    "mí", "mismo", "ni", "no", "nos", "nosotras", "nosotros", "nuestro", "o",
    "os", "otra", "otras", "otro", "otros", "para", "pero", "poco", "por",
    "porque", "que", "quien", "quienes", "qué", "se", "sea", "ser", "si", "sin",
    "sobre", "son", "su", "sus", "también", "tanto", "te", "tenemos", "tiene",
    "tienen", "todo", "todos", "tu", "tus", "un", "una", "uno", "unos", "unas",
    "vos", "vosotras", "vosotros", "vuestra", "ya", "yo", "él", "éstos",
}

# Stopwords base en inglés
STOPWORDS_EN = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "not", "no", "nor",
    "it", "its", "this", "that", "these", "those", "i", "me", "my", "we", "our",
    "you", "your", "he", "him", "his", "she", "her", "they", "them", "their",
    "what", "which", "who", "whom", "when", "where", "why", "how",
    "all", "each", "every", "both", "few", "more", "most", "other", "some",
    "such", "than", "too", "very", "just", "about", "above", "after", "again",
    "also", "any", "because", "before", "below", "between", "during", "into",
    "over", "same", "so", "then", "there", "through", "under", "until", "up",
    "only", "own", "here", "out", "off", "once", "further", "while", "now",
}

ALL_STOPWORDS_ES = STOPWORDS_ES | config.CUSTOM_STOPWORDS
ALL_STOPWORDS_EN = STOPWORDS_EN | config.CUSTOM_STOPWORDS_EN

# Backward compatibility
ALL_STOPWORDS = ALL_STOPWORDS_ES


def tokenize_regex(text: str, lang: str = "es") -> list[str]:
    """
    Tokenización simple con regex.
    Fallback cuando spaCy no está disponible.
    Convierte a minúsculas, extrae palabras de ≥3 caracteres.
    """
    if lang == "en":
        tokens = re.findall(r"\b[a-z]{3,}\b", text.lower())
        stopwords = ALL_STOPWORDS_EN
    else:
        tokens = re.findall(r"\b[a-záéíóúüñ]{3,}\b", text.lower())
        stopwords = ALL_STOPWORDS_ES
    return [t for t in tokens if t not in stopwords]


def load_spacy(lang: str = "es"):
    """Intenta cargar spaCy para el idioma indicado. Retorna None si no disponible."""
    model = config.SPACY_MODEL if lang == "es" else config.SPACY_MODEL_EN
    try:
        import spacy
        nlp = spacy.load(model)
        log.info(f"spaCy cargado: {model}")
        return nlp
    except Exception as e:
        log.warning(f"spaCy ({model}) no disponible ({e}). Usando tokenización regex.")
        return None


def tokenize_spacy(text: str, nlp, lang: str = "es") -> list[str]:
    """
    Tokenización con spaCy: lematización + filtro de stopwords y POS.
    Solo mantiene sustantivos, verbos y adjetivos.
    """
    stopwords = ALL_STOPWORDS_ES if lang == "es" else ALL_STOPWORDS_EN
    doc = nlp(text[:100_000])  # spaCy tiene límite de tokens
    lemmas = []
    for token in doc:
        if (
            not token.is_stop
            and not token.is_punct
            and not token.is_space
            and token.pos_ in {"NOUN", "VERB", "ADJ", "PROPN"}
            and len(token.lemma_) >= 3
            and token.lemma_.lower() not in stopwords
        ):
            lemmas.append(token.lemma_.lower())
    return lemmas


def tokenize_corpus(df: pd.DataFrame, use_spacy: bool = True) -> pd.DataFrame:
    """Añade columna 'tokens' al DataFrame. Selecciona idioma por fuente."""
    # Carga modelos para cada idioma presente
    nlp_es = load_spacy("es") if use_spacy else None
    nlp_en = None
    if use_spacy and "US" in df["fuente"].values:
        nlp_en = load_spacy("en")

    tokens_col = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Tokenizando", ncols=80):
        text = row["texto_limpio"]
        lang = "en" if row.get("fuente") == "US" else "es"
        nlp = nlp_en if lang == "en" else nlp_es

        if nlp:
            tokens = tokenize_spacy(text, nlp, lang=lang)
        else:
            tokens = tokenize_regex(text, lang=lang)
        tokens_col.append(" ".join(tokens))

    df["tokens"] = tokens_col
    df["num_tokens"] = df["tokens"].apply(lambda t: len(t.split()))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ESTADÍSTICAS DESCRIPTIVAS
# ══════════════════════════════════════════════════════════════════════════════

def compute_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Genera tabla de estadísticas descriptivas por fuente y partido."""
    stats = (
        df.groupby(["fuente", "partido"])
        .agg(
            n_intervenciones=("id", "count"),
            palabras_mean=("num_palabras", "mean"),
            palabras_total=("num_palabras", "sum"),
            n_oradores=("orador", "nunique"),
        )
        .reset_index()
    )
    stats["palabras_mean"] = stats["palabras_mean"].round(0).astype(int)
    return stats.sort_values(["fuente", "n_intervenciones"], ascending=[True, False])


def build_vocabulary(df: pd.DataFrame, top_n: int = 5000) -> list[tuple]:
    """Construye vocabulario con frecuencias del corpus tokenizado."""
    all_tokens = " ".join(df["tokens"].dropna()).split()
    return Counter(all_tokens).most_common(top_n)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Preprocesa el corpus unificado")
    parser.add_argument("--no-spacy", action="store_true",
                        help="Usa tokenización regex en lugar de spaCy")
    args = parser.parse_args()

    # 1. Carga corpus
    corpus_path = config.PROCESSED_DIR / "corpus_unificado.csv"
    if not corpus_path.exists():
        log.error(f"No existe el corpus en {corpus_path}")
        log.error("Corre primero: python modules/03_extract_text.py")
        return

    log.info(f"Cargando corpus: {corpus_path}")
    df = pd.read_csv(corpus_path, encoding="utf-8-sig")
    log.info(f"Intervenciones cargadas: {len(df):,}")

    # 2. Limpieza
    log.info("Limpiando texto...")
    df["texto_limpio"] = df["texto"].apply(clean_text)
    df = df[df["texto_limpio"].str.split().str.len() >= config.MIN_TOKENS]
    log.info(f"Tras limpieza: {len(df):,} intervenciones")

    # 3. Tokenización
    df = tokenize_corpus(df, use_spacy=not args.no_spacy)
    df = df[df["num_tokens"] >= 10]  # mínimo de tokens significativos

    # 4. Guarda corpus limpio
    clean_path = config.PROCESSED_DIR / "corpus_limpio.csv"
    df[["id","fuente","fecha","año","partido","orador","genero",
        "texto_limpio","num_palabras","tema_sesion"]].to_csv(
        clean_path, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8-sig"
    )
    log.info(f"Corpus limpio → {clean_path}")

    # 5. Guarda corpus tokenizado
    tokens_path = config.PROCESSED_DIR / "corpus_tokens.csv"
    df[["id","fuente","fecha","año","partido","tokens","num_tokens"]].to_csv(
        tokens_path, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8-sig"
    )
    log.info(f"Corpus tokens → {tokens_path}")

    # 6. Estadísticas
    stats = compute_statistics(df)
    stats_path = config.PROCESSED_DIR / "estadisticas.csv"
    stats.to_csv(stats_path, index=False, encoding="utf-8-sig")
    log.info(f"Estadísticas → {stats_path}")

    log.info("\n── Vista previa de estadísticas ─────────")
    print(stats.to_string(index=False))

    # 7. Vocabulario
    vocab = build_vocabulary(df)
    vocab_path = config.PROCESSED_DIR / "vocabulario.txt"
    with open(vocab_path, "w", encoding="utf-8") as f:
        for word, freq in vocab:
            f.write(f"{word}\t{freq}\n")
    log.info(f"\nVocabulario ({len(vocab)} términos) → {vocab_path}")
    log.info("Top 20 términos:")
    for word, freq in vocab[:20]:
        log.info(f"  {word}: {freq:,}")


if __name__ == "__main__":
    main()
