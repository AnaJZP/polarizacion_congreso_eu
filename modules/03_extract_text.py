"""
Módulo 03 — Extracción de texto y metadatos
============================================
Lee los archivos XML (ParlaMint-ES) y PDFs (Gaceta MX),
extrae el texto de cada intervención y sus metadatos,
y produce un CSV unificado con columnas normalizadas.

Esquema de salida (data/processed/corpus_unificado.csv):
  - id          : identificador único
  - fuente      : "ES" | "MX"
  - fecha       : YYYY-MM-DD
  - año         : int
  - legislatura : nombre de la cámara/período
  - partido     : siglas del partido
  - orador      : nombre (cuando está disponible)
  - genero      : M | F | unknown
  - texto       : texto completo de la intervención
  - num_palabras: int
  - tema_sesion : título de la sesión (cuando está disponible)

Uso:
    python modules/03_extract_text.py
    python modules/03_extract_text.py --source es   # solo ParlaMint
    python modules/03_extract_text.py --source mx   # solo Gaceta MX
"""

import sys
import re
import logging
import argparse
import csv
import uuid
from pathlib import Path
from xml.etree import ElementTree as ET

import pdfplumber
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

# Namespaces TEI usados en ParlaMint
NS = {
    "tei": "http://www.tei-c.org/ns/1.0",
    "xml": "http://www.w3.org/XML/1998/namespace"
}


# ══════════════════════════════════════════════════════════════════════════════
# EXTRACCIÓN — ParlaMint (XML/TEI + meta TSV)
# ══════════════════════════════════════════════════════════════════════════════

# Mapping from ParlaMint party codes to standard abbreviations
PARTY_MAP_ES = {
    "PSOE": "PSOE",
    "PP": "PP", "PP-Foro": "PP",
    "VOX": "VOX",
    "UP": "UP", "UP-ECP": "UP", "UP-IU": "UP", "UP-EC": "UP",
    "Podemos": "UP",
    "Cs": "Cs",
    "ERC-S": "ERC", "ERC": "ERC",
    "EH Bildu": "Bildu", "EH-Bildu": "Bildu",
    "PNV": "PNV", "EAJ-PNV": "PNV",
    "CUP-PR": "CUP", "CUP": "CUP",
    "JxCat": "JxCat", "JxCat-Junts": "JxCat",
    "CC": "CC",
    "Más País-Equo": "Más País",
    "BNG": "BNG",
    "NA+": "NA+",
    "PRC": "PRC",
    "Teruel Existe": "Teruel Existe",
    "Compromís": "Compromís",
    "Mixto": "Mixto",
}


def _normalize_party_es(raw: str) -> str:
    """Normaliza partido español al estándar del proyecto."""
    raw = raw.strip()
    if raw in PARTY_MAP_ES:
        return PARTY_MAP_ES[raw]
    # Try partial match
    for key, val in PARTY_MAP_ES.items():
        if key in raw or raw in key:
            return val
    return raw if raw and raw != "-" else "unknown"


def _extract_meta_tsvs(parlamint_dir: Path, years: list[int]) -> dict:
    """
    Extrae los meta TSV del tgz y construye un lookup: utterance_id -> metadata.
    ParlaMint 5.0 distribuye archivos -meta.tsv con info de partido/orador/género.
    """
    import tarfile

    tgz_path = parlamint_dir / "ParlaMint-ES.tgz"
    if not tgz_path.exists():
        log.warning(f"No se encontró {tgz_path} — metadatos de partido no disponibles")
        return {}

    lookup = {}
    try:
        with tarfile.open(tgz_path, "r:gz") as tf:
            meta_members = [
                m for m in tf.getmembers()
                if m.name.endswith("-meta.tsv") and "-en" not in m.name and m.isfile()
            ]

            # Filter by year
            if years:
                meta_members = [m for m in meta_members if any(str(y) in m.name for y in years)]

            log.info(f"Leyendo {len(meta_members)} archivos meta TSV de ParlaMint...")

            for member in meta_members:
                with tf.extractfile(member) as src:
                    lines = src.read().decode("utf-8").split("\n")
                    if len(lines) < 2:
                        continue
                    headers = lines[0].strip().split("\t")

                    # Find column indices
                    idx = {}
                    for col in ["ID", "Speaker_party", "Speaker_name", "Speaker_gender", "Party_orientation"]:
                        if col in headers:
                            idx[col] = headers.index(col)

                    for line in lines[1:]:
                        if not line.strip():
                            continue
                        fields = line.strip().split("\t")
                        if len(fields) <= max(idx.values(), default=0):
                            continue

                        uid = fields[idx.get("ID", 0)]
                        partido_raw = fields[idx["Speaker_party"]] if "Speaker_party" in idx else ""
                        nombre = fields[idx["Speaker_name"]] if "Speaker_name" in idx else "unknown"
                        genero = fields[idx["Speaker_gender"]] if "Speaker_gender" in idx else "unknown"

                        lookup[uid] = {
                            "partido": _normalize_party_es(partido_raw),
                            "orador": nombre if nombre and nombre != "-" else "unknown",
                            "genero": genero if genero in ("M", "F") else "unknown",
                        }
    except Exception as e:
        log.error(f"Error leyendo meta TSVs: {e}")

    log.info(f"Metadatos de orador cargados: {len(lookup):,} entradas")
    return lookup


def extract_parlamint_file(xml_path: Path, meta_lookup: dict) -> list[dict]:
    """Extrae todas las intervenciones de un archivo TEI-XML de ParlaMint."""
    records = []
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as e:
        log.warning(f"XML malformado: {xml_path.name} — {e}")
        return records

    # Fecha desde el nombre del archivo: ParlaMint-ES_2021-03-15.xml
    date_match = re.search(r"(\d{4}-\d{2}-\d{2})", xml_path.stem)
    file_date = date_match.group(1) if date_match else "unknown"

    # Título de la sesión
    title_elem = root.find(".//tei:titleStmt/tei:title", NS)
    tema_sesion = title_elem.text.strip() if title_elem is not None and title_elem.text else ""

    # Itera sobre las intervenciones <u> (utterances)
    for u in root.iter(f"{{{NS['tei']}}}u"):
        # Texto completo de la intervención
        texto = " ".join(
            seg.text.strip()
            for seg in u.iter(f"{{{NS['tei']}}}seg")
            if seg.text and seg.text.strip()
        )
        if not texto:
            # Fallback: texto directo en <u>
            texto = (u.text or "").strip()

        if len(texto.split()) < config.MIN_TOKENS:
            continue

        # Get utterance ID and look up metadata
        uid = u.get(f"{{{NS['xml']}}}id", "")
        meta = meta_lookup.get(uid, {"partido": "unknown", "orador": "unknown", "genero": "unknown"})

        records.append({
            "id": str(uuid.uuid4())[:8],
            "fuente": "ES",
            "fecha": file_date,
            "año": int(file_date[:4]) if file_date != "unknown" else 0,
            "legislatura": "Congreso de los Diputados (España)",
            "partido": meta["partido"],
            "orador": meta["orador"],
            "genero": meta["genero"],
            "texto": texto,
            "num_palabras": len(texto.split()),
            "tema_sesion": tema_sesion[:120]
        })

    return records


def extract_all_parlamint(parlamint_dir: Path, years: list[int]) -> list[dict]:
    """Extrae todas las intervenciones del corpus ParlaMint-ES."""
    # First load speaker metadata from TSV files
    meta_lookup = _extract_meta_tsvs(parlamint_dir, years)

    xml_files = sorted(parlamint_dir.glob("*.xml"))
    # Exclude the root corpus file
    xml_files = [f for f in xml_files if "ParlaMint-ES_" in f.name]
    if years:
        xml_files = [f for f in xml_files if any(str(y) in f.name for y in years)]

    log.info(f"Procesando {len(xml_files)} archivos XML de ParlaMint...")
    all_records = []

    for xml_path in tqdm(xml_files, desc="ParlaMint-ES", ncols=80):
        records = extract_parlamint_file(xml_path, meta_lookup)
        all_records.extend(records)

    log.info(f"Intervenciones extraídas (ES): {len(all_records):,}")

    # Report party distribution
    from collections import Counter
    parties = Counter(r["partido"] for r in all_records)
    log.info(f"Partidos encontrados: {dict(parties.most_common(15))}")

    return all_records


# ══════════════════════════════════════════════════════════════════════════════
# EXTRACCIÓN — Gaceta Parlamentaria México (PDF)
# ══════════════════════════════════════════════════════════════════════════════

# Patrón de intervención: "NOMBRE DEL DIPUTADO (partido): texto..."
SPEAKER_PATTERN = re.compile(
    r"^(?:EL|LA|LOS|LAS)?\s*"
    r"(?:DIPUTAD[OA]|SENADOR[A]|PRESIDENTE|PRESIDENTA|SECRETARI[OA])?\s*"
    r"([A-ZÁÉÍÓÚÑÜ][A-ZÁÉÍÓÚÑÜ\s]{5,50}?)"   # nombre en mayúsculas
    r"(?:\s*\(([^)]{2,30})\))?"                # (partido) opcional
    r"\s*:(.+)",                                # texto
    re.DOTALL
)

PARTIDO_ALIASES = {
    "MORENA": "MORENA", "MOR": "MORENA",
    "PAN": "PAN", "ACCIÓN NACIONAL": "PAN",
    "PRI": "PRI", "REVOLUCIONARIO INSTITUCIONAL": "PRI",
    "MC": "MC", "MOVIMIENTO CIUDADANO": "MC",
    "PT": "PT", "TRABAJO": "PT",
    "PVEM": "PVEM", "VERDE": "PVEM",
    "PRD": "PRD", "REVOLUCIÓN DEMOCRÁTICA": "PRD",
    "NA": "NA", "NUEVA ALIANZA": "NA",
}


def normalize_partido(raw: str) -> str:
    raw_upper = raw.upper().strip()
    for key, val in PARTIDO_ALIASES.items():
        if key in raw_upper:
            return val
    return raw_upper[:20]  # devuelve lo que sea, recortado


def extract_date_from_filename(filename: str) -> str:
    """Extrae fecha YYYY-MM-DD del nombre de archivo MX_LXV_20230315_I-1.pdf"""
    m = re.search(r"(\d{4})(\d{2})(\d{2})", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return "unknown"


def extract_pdf_interventions(pdf_path: Path) -> list[dict]:
    """
    Extrae intervenciones de un PDF de la Gaceta Parlamentaria.
    Heurística: líneas en MAYÚSCULAS seguidas de ':' son turnos de orador.
    """
    records = []
    date_str = extract_date_from_filename(pdf_path.name)
    year = int(date_str[:4]) if date_str != "unknown" else 0

    try:
        with pdfplumber.open(pdf_path) as pdf:
            full_text = "\n".join(
                page.extract_text() or "" for page in pdf.pages
            )
    except Exception as e:
        log.warning(f"No se pudo leer {pdf_path.name}: {e}")
        return records

    if not full_text.strip():
        return records

    # Segmentación: divide por turnos de orador
    # Buscamos bloques que empiezan con un patrón de orador
    blocks = re.split(r"\n(?=[A-ZÁÉÍÓÚÑÜ]{4,}[^a-záéíóúñü\n]*:)", full_text)

    tema_sesion = ""
    # El primer bloque suele tener el título de la sesión
    if blocks:
        primera_linea = blocks[0].strip().split("\n")[0]
        tema_sesion = primera_linea[:120]

    for block in blocks[1:]:  # Omite cabecera
        m = SPEAKER_PATTERN.match(block.strip())
        if not m:
            continue

        orador_raw = m.group(1).strip().title()
        partido_raw = m.group(2) or "unknown"
        texto = m.group(3).strip()
        texto = re.sub(r"\s+", " ", texto)  # normaliza espacios

        if len(texto.split()) < config.MIN_TOKENS:
            continue

        records.append({
            "id": str(uuid.uuid4())[:8],
            "fuente": "MX",
            "fecha": date_str,
            "año": year,
            "legislatura": "Cámara de Diputados (México)",
            "partido": normalize_partido(partido_raw),
            "orador": orador_raw,
            "genero": "unknown",  # No disponible en PDF
            "texto": texto,
            "num_palabras": len(texto.split()),
            "tema_sesion": tema_sesion
        })

    return records


def extract_all_pdfs(pdf_dir: Path) -> list[dict]:
    """Extrae intervenciones de todos los PDFs descargados."""
    pdfs = sorted(pdf_dir.glob("MX_*.pdf"))
    log.info(f"Procesando {len(pdfs)} PDFs de la Gaceta MX...")
    all_records = []

    for pdf_path in tqdm(pdfs, desc="Gaceta MX", ncols=80):
        records = extract_pdf_interventions(pdf_path)
        all_records.extend(records)

    log.info(f"Intervenciones extraídas (MX): {len(all_records):,}")
    return all_records


# ══════════════════════════════════════════════════════════════════════════════
# EXTRACCIÓN — Congressional Record EE.UU. (CSV pre-descargado)
# ══════════════════════════════════════════════════════════════════════════════

def extract_all_congress_us(us_data_dir: Path) -> list[dict]:
    """
    Lee el CSV de discursos del Congressional Record previamente descargado
    por el módulo 01b_download_congress_us.py y lo transforma al esquema
    unificado del corpus.
    """
    csv_path = us_data_dir / "speeches_raw.csv"
    if not csv_path.exists():
        log.warning(f"No se encontró {csv_path}")
        log.warning("Corre primero: python modules/01b_download_congress_us.py")
        return []

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    log.info(f"Leyendo {len(df):,} discursos del Congressional Record...")

    records = []
    for _, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        if len(text.split()) < config.MIN_TOKENS:
            continue

        date_str = str(row.get("date", "unknown"))
        year = int(date_str[:4]) if date_str != "unknown" and len(date_str) >= 4 else 0

        chamber = str(row.get("section", ""))
        if "House" in chamber:
            legislatura = "House of Representatives (USA)"
        elif "Senate" in chamber:
            legislatura = "Senate (USA)"
        else:
            legislatura = "US Congress"

        records.append({
            "id": str(row.get("id", uuid.uuid4()))[:8],
            "fuente": "US",
            "fecha": date_str,
            "año": year,
            "legislatura": legislatura,
            "partido": str(row.get("party", "Unknown")),
            "orador": str(row.get("speaker_name", "unknown")),
            "genero": "unknown",
            "texto": text,
            "num_palabras": len(text.split()),
            "tema_sesion": str(row.get("title", ""))[:120],
        })

    log.info(f"Intervenciones extraídas (US): {len(records):,}")

    # Report party distribution
    from collections import Counter
    parties = Counter(r["partido"] for r in records)
    log.info(f"Partidos encontrados: {dict(parties.most_common(10))}")

    return records


# ══════════════════════════════════════════════════════════════════════════════
# UNIFICACIÓN Y EXPORTACIÓN
# ══════════════════════════════════════════════════════════════════════════════

COLUMNS = [
    "id", "fuente", "fecha", "año", "legislatura",
    "partido", "orador", "genero", "texto",
    "num_palabras", "tema_sesion"
]


def save_corpus(records: list[dict], out_path: Path):
    df = pd.DataFrame(records, columns=COLUMNS)
    df = df.drop_duplicates(subset=["texto"])
    df = df[df["num_palabras"] >= config.MIN_TOKENS]
    df = df.reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8-sig")

    log.info("── Corpus unificado ─────────────────────")
    log.info(f"Total intervenciones: {len(df):,}")
    for src in df["fuente"].unique():
        label = {"ES": "España (ES)", "MX": "México (MX)", "US": "EE.UU. (US)"}.get(src, src)
        log.info(f"  {label}: {len(df[df.fuente==src]):,}")
    log.info(f"Palabras promedio por intervención: {df.num_palabras.mean():.0f}")
    log.info(f"Guardado en: {out_path}")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Extrae texto y metadatos del corpus")
    parser.add_argument("--source", choices=["es", "mx", "us", "all"], default="all",
                        help="Fuente a procesar (default: all)")
    args = parser.parse_args()

    records = []

    if args.source in ("es", "all"):
        es_records = extract_all_parlamint(config.PARLAMINT_DIR, config.PARLAMINT_YEARS)
        records.extend(es_records)

    if args.source in ("mx",):
        mx_records = extract_all_pdfs(config.RAW_PDF_DIR)
        records.extend(mx_records)

    if args.source in ("us", "all"):
        us_records = extract_all_congress_us(config.US_DATA_DIR)
        records.extend(us_records)

    if not records:
        log.error("No se extrajeron registros. ¿Están los datos descargados?")
        log.error("Corre primero: python modules/01_download_parlamint.py")
        log.error("          y/o: python modules/01b_download_congress_us.py")
        return

    out_path = config.PROCESSED_DIR / "corpus_unificado.csv"
    save_corpus(records, out_path)


if __name__ == "__main__":
    main()

