"""
config.py — Parámetros globales del proyecto
Edita aquí antes de correr cualquier módulo.
"""

from pathlib import Path

# ─────────────────────────────────────────────
# RUTAS
# ─────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DATA_DIR      = BASE_DIR / "data"
RAW_PDF_DIR   = DATA_DIR / "raw_pdf"
PARLAMINT_DIR = DATA_DIR / "parlamint"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR   = DATA_DIR / "results"

for d in [RAW_PDF_DIR, PARLAMINT_DIR, PROCESSED_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# CORPUS MÉXICO — Gaceta Parlamentaria
# ─────────────────────────────────────────────
MX_BASE_URL = "https://gaceta.diputados.gob.mx"

# Legislaturas disponibles: "LXV" (2021-2024), "LXVI" (2024-)
MX_LEGISLATURA = "LXV"

# Años a descargar (lista)
MX_YEARS = [2022, 2023, 2024]

# Palabras clave para filtrar sesiones relevantes (dejar vacío = todo)
# Ejemplo: temas de alta polarización
MX_KEYWORDS = [
    "migración", "seguridad", "reforma judicial", "derechos humanos",
    "violencia", "corrupción", "democracia", "desigualdad",
    "guardia nacional", "poder judicial", "constitución"
]

# Número máximo de PDFs a descargar (None = sin límite)
MX_MAX_PDFS = 200

# ─────────────────────────────────────────────
# CORPUS ESPAÑA — ParlaMint
# ─────────────────────────────────────────────
# URL directa al archivo del corpus español en CLARIN
PARLAMINT_ES_URL = (
    "https://www.clarin.si/repository/xmlui/bitstream/handle/"
    "11356/2004/ParlaMint-ES.tgz?sequence=8&isAllowed=y"
)

# Si ya tienes el zip descargado manualmente, indica la ruta aquí:
PARLAMINT_LOCAL_ZIP = None  # ej: Path("/home/user/Downloads/ParlaMint-ES.tei.zip")

# Años a usar del corpus ParlaMint (filtro posterior)
PARLAMINT_YEARS = [2021, 2022, 2023]

# Partidos a incluir (dejar vacío = todos)
# Valores del corpus: "PP", "PSOE", "VOX", "UP", "Cs", "ERC", etc.
PARLAMINT_PARTIES = []  # [] = todos

# ─────────────────────────────────────────────
# CORPUS EE.UU. — Congressional Record (2025)
# ─────────────────────────────────────────────
US_API_BASE = "https://api.congress.gov/v3"
US_API_KEY  = "DEMO_KEY"           # funcional sin registro
US_VOLUME   = 171                  # Volumen 171 = 2025 (119th Congress)
US_CONGRESS = 119

# Secciones del Congressional Record a descargar
US_SECTIONS = ["House Section", "Senate Section"]

# Número máximo de issues (días de sesión) a procesar
US_MAX_ISSUES = 250

# Directorio para datos US
US_DATA_DIR = DATA_DIR / "congress_us"
US_DATA_DIR.mkdir(parents=True, exist_ok=True)

# URL del dataset de legisladores (para mapeo nombre → partido)
US_LEGISLATORS_URL = (
    "https://theunitedstates.io/congress-legislators/"
    "legislators-current.json"
)

# ─────────────────────────────────────────────
# PREPROCESAMIENTO
# ─────────────────────────────────────────────
# Modelo spaCy español (requiere: python -m spacy download es_core_news_lg)
SPACY_MODEL = "es_core_news_lg"

# Modelo spaCy inglés (requiere: python -m spacy download en_core_web_sm)
SPACY_MODEL_EN = "en_core_web_sm"

# Longitud mínima de intervención (palabras) para incluirla
MIN_TOKENS = 60

# Stopwords adicionales al vocabulario de spaCy
CUSTOM_STOPWORDS = {
    "señor", "señora", "presidente", "presidenta", "diputado", "diputada",
    "senador", "senadora", "honorable", "cámara", "congreso", "república",
    "artículo", "proyecto", "ley", "decreto", "acuerdo"
}

# Stopwords parlamentarias adicionales para corpus US (inglés)
CUSTOM_STOPWORDS_EN = {
    "mr", "mrs", "ms", "speaker", "chairman", "chairwoman", "president",
    "senator", "representative", "gentleman", "gentlewoman", "colleague",
    "congress", "house", "senate", "chamber", "bill", "act", "amendment",
    "resolution", "motion", "vote", "yield", "reclaiming", "time",
    "madam", "clerk", "objection", "order", "quorum", "pursuant"
}

# ─────────────────────────────────────────────
# TOPIC MODELING
# ─────────────────────────────────────────────
LDA_NUM_TOPICS    = 8
LDA_PASSES        = 30
LDA_RANDOM_STATE  = 42

# ─────────────────────────────────────────────
# MODELO DE SENTIMIENTO / POLARIZACIÓN
# ─────────────────────────────────────────────
# Opciones:
#   "beto"    → dccuchile/bert-base-spanish-wwm-cased  (requiere torch)
#   "roberta" → PlanTL-GOB-ES/roberta-base-bne          (requiere torch)
#   "lexicon" → análisis basado en lexicón (sin GPU, más liviano)
SENTIMENT_MODEL = "lexicon"

# Ruta al lexicón de polaridad (incluido en el proyecto)
LEXICON_PATH = BASE_DIR / "modules" / "lexicon_es.csv"

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
LOG_LEVEL = "INFO"   # DEBUG | INFO | WARNING | ERROR
