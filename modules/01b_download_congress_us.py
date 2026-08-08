"""
Módulo 01b — Descarga del Congressional Record de EE.UU. (2025)
================================================================
Descarga discursos del piso legislativo (House y Senate) del
Congressional Record vía la API de congress.gov, y mapea cada
orador a su partido (Democrat / Republican / Independent) usando
el dataset de legisladores del proyecto unitedstates/congress-legislators.

Salidas (data/congress_us/):
  - legislators.json     — cache del dataset de legisladores
  - speeches_raw.csv     — discursos crudos con metadatos

Uso:
    python modules/01b_download_congress_us.py
    python modules/01b_download_congress_us.py --max-issues 10   # prueba rápida
"""

import sys
import re
import json
import csv
import time
import logging
import argparse
import uuid
from pathlib import Path
from collections import Counter

try:
    import yaml
except ImportError:
    yaml = None

import requests
from bs4 import BeautifulSoup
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
# LEGISLATOR LOOKUP (nombre → partido)
# ══════════════════════════════════════════════════════════════════════════════

def download_legislators(cache_path: Path) -> list[dict]:
    """Descarga o lee del cache el dataset de legisladores actuales."""
    if cache_path.exists():
        log.info(f"Legisladores en cache: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Intentar primero YAML (fuente principal), luego JSON (fallback)
    yaml_url = (
        "https://raw.githubusercontent.com/unitedstates/"
        "congress-legislators/main/legislators-current.yaml"
    )

    log.info(f"Descargando legisladores desde GitHub (YAML)...")
    resp = requests.get(yaml_url, timeout=60)
    resp.raise_for_status()

    if yaml is not None:
        data = yaml.safe_load(resp.text)
    else:
        # Fallback: parseo manual simplificado del YAML
        log.warning("PyYAML no instalado. Intentando parseo simplificado...")
        data = _parse_yaml_fallback(resp.text)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    log.info(f"Legisladores descargados: {len(data)}")
    return data


def _parse_yaml_fallback(text: str) -> list[dict]:
    """
    Parseo simplificado del YAML de legisladores cuando PyYAML no está instalado.
    Extrae solo nombre, apellido, partido y cámara del último término.
    """
    legislators = []
    current = None
    for line in text.split("\n"):
        line = line.rstrip()
        if line.startswith("- id:"):
            if current:
                legislators.append(current)
            current = {"name": {}, "terms": []}
        elif current is not None:
            stripped = line.strip()
            if stripped.startswith("first:"):
                current["name"]["first"] = stripped.split(":", 1)[1].strip().strip("'\"")
            elif stripped.startswith("last:") and "name" in current:
                if "last" not in current["name"]:
                    current["name"]["last"] = stripped.split(":", 1)[1].strip().strip("'\"")
            elif stripped.startswith("- type:"):
                current["terms"].append({"type": stripped.split(":", 1)[1].strip()})
            elif stripped.startswith("party:") and current["terms"]:
                current["terms"][-1]["party"] = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("state:") and current["terms"]:
                if "state" not in current["terms"][-1]:
                    current["terms"][-1]["state"] = stripped.split(":", 1)[1].strip()
    if current:
        legislators.append(current)
    return legislators


def build_legislator_lookup(legislators: list[dict]) -> dict:
    """
    Construye un diccionario de búsqueda:
      APELLIDO_UPPER → {"party": str, "full_name": str, "state": str, "chamber": str}

    Para manejar apellidos duplicados (ej. dos Smith), almacena lista.
    """
    lookup = {}

    for leg in legislators:
        name = leg.get("name", {})
        last = name.get("last", "").upper().strip()
        first = name.get("first", "")
        full = f"{first} {last}".strip()

        # Último término activo
        terms = leg.get("terms", [])
        if not terms:
            continue
        current = terms[-1]
        party = current.get("party", "Unknown")
        state = current.get("state", "")
        chamber = current.get("type", "")  # "rep" or "sen"

        entry = {
            "party": party,
            "full_name": full,
            "first": first,
            "state": state,
            "chamber": chamber,
        }

        if last not in lookup:
            lookup[last] = []
        lookup[last].append(entry)

    log.info(f"Lookup de legisladores: {len(lookup)} apellidos únicos")
    return lookup


def resolve_party(speaker_name: str, lookup: dict, chamber_hint: str = "") -> tuple[str, str]:
    """
    Dado un nombre de orador (ej. 'PELOSI', 'Mr. JOHNSON of Louisiana'),
    resuelve partido y nombre completo.

    Retorna (partido, nombre_completo).
    """
    # Limpia prefijos
    clean = re.sub(r"^(Mr\.|Ms\.|Mrs\.|Miss)\s*", "", speaker_name, flags=re.IGNORECASE).strip()
    # Extrae apellido principal (antes de "of STATE")
    m = re.match(r"([A-Za-z\-']+)", clean)
    if not m:
        return "Unknown", speaker_name
    last = m.group(1).upper()

    candidates = lookup.get(last, [])
    if not candidates:
        return "Unknown", speaker_name

    if len(candidates) == 1:
        c = candidates[0]
        return c["party"], c["full_name"]

    # Múltiples candidatos: intentar desambiguar por cámara
    if chamber_hint:
        chamber_code = "rep" if "house" in chamber_hint.lower() else "sen"
        filtered = [c for c in candidates if c["chamber"] == chamber_code]
        if len(filtered) == 1:
            return filtered[0]["party"], filtered[0]["full_name"]
        if filtered:
            candidates = filtered

    # Desambiguar por estado mencionado ("of Louisiana")
    state_match = re.search(r"of\s+([A-Za-z\s]+)$", clean, re.IGNORECASE)
    if state_match:
        state_name = state_match.group(1).strip().upper()
        # Mapeo de nombres de estado a abreviatura
        STATE_ABBR = {
            "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR",
            "CALIFORNIA": "CA", "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE",
            "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI", "IDAHO": "ID",
            "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS",
            "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME", "MARYLAND": "MD",
            "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN",
            "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE",
            "NEVADA": "NV", "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ",
            "NEW MEXICO": "NM", "NEW YORK": "NY", "NORTH CAROLINA": "NC",
            "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK", "OREGON": "OR",
            "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI", "SOUTH CAROLINA": "SC",
            "SOUTH DAKOTA": "SD", "TENNESSEE": "TN", "TEXAS": "TX", "UTAH": "UT",
            "VERMONT": "VT", "VIRGINIA": "VA", "WASHINGTON": "WA",
            "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY",
            "DISTRICT OF COLUMBIA": "DC",
        }
        abbr = STATE_ABBR.get(state_name, state_name)
        for c in candidates:
            if c["state"].upper() == abbr:
                return c["party"], c["full_name"]

    # Fallback: devuelve el primero
    return candidates[0]["party"], candidates[0]["full_name"]


# ══════════════════════════════════════════════════════════════════════════════
# API CLIENT — GovInfo (api.govinfo.gov)
# Mucho más permisivo que congress.gov con DEMO_KEY
# ══════════════════════════════════════════════════════════════════════════════

class GovInfoAPI:
    """Cliente para la API de GovInfo. Más permisiva que congress.gov."""

    BASE = "https://api.govinfo.gov"

    def __init__(self, api_key: str = "DEMO_KEY"):
        self.key = api_key
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        self._last_request = 0

    def get(self, url: str, params: dict = None) -> dict | None:
        """GET con rate limiting moderado (0.5s entre requests)."""
        if params is None:
            params = {}
        params["api_key"] = self.key

        elapsed = time.time() - self._last_request
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)

        for attempt in range(5):
            try:
                self._last_request = time.time()
                resp = self.session.get(url, params=params, timeout=30)

                if resp.status_code == 429:
                    wait = 5 * (attempt + 1)
                    log.warning(f"Rate limited. Esperando {wait}s... (intento {attempt+1}/5)")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                return resp.json()

            except requests.RequestException as e:
                log.warning(f"Error en request (intento {attempt+1}/5): {e}")
                time.sleep(2 * (attempt + 1))

        log.error(f"Falló después de 5 intentos: {url}")
        return None

    def get_html(self, url: str) -> str | None:
        """Descarga HTML directo de GovInfo (contenido de artículo)."""
        elapsed = time.time() - self._last_request
        if elapsed < 0.3:
            time.sleep(0.3 - elapsed)

        for attempt in range(3):
            try:
                self._last_request = time.time()
                resp = self.session.get(url, timeout=30)
                if resp.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                if resp.status_code in (404, 403):
                    return None
                resp.raise_for_status()
                return resp.text
            except requests.RequestException as e:
                log.debug(f"Error descargando {url}: {e}")
                time.sleep(2 ** attempt)
        return None


# ══════════════════════════════════════════════════════════════════════════════
# PARSING DE DISCURSOS DESDE HTML DEL CONGRESSIONAL RECORD
# ══════════════════════════════════════════════════════════════════════════════

# Patrón para identificar oradores en el texto del CR
# Ej: "Mr. JOHNSON.", "Ms. PELOSI.", "The SPEAKER pro tempore."
SPEAKER_RE = re.compile(
    r"(?:^|\n)\s*"
    r"((?:Mr|Ms|Mrs|Miss)\.\s+[A-Z][A-Z\-']+(?:\s+of\s+[A-Za-z\s]+)?)"
    r"\s*\.",
    re.MULTILINE
)

# Patrones para texto procesal/no sustantivo que queremos filtrar
PROCEDURAL_PATTERNS = [
    r"^The (?:SPEAKER|PRESIDENT|CHAIR|CLERK|PRESIDING OFFICER)",
    r"^PRAYER$",
    r"^THE JOURNAL$",
    r"^PLEDGE OF ALLEGIANCE$",
    r"^ADJOURNMENT$",
    r"^RECESS$",
    r"^MOMENT OF SILENCE",
    r"^DESIGNATION OF THE SPEAKER",
    r"^COMMUNICATION FROM",
    r"^ENROLLED BILL",
    r"^EXECUTIVE COMMUNICATIONS",
    r"^REPORTS OF COMMITTEES",
    r"^ADDITIONAL SPONSORS",
    r"^AMENDMENTS SUBMITTED",
]
PROCEDURAL_RE = re.compile("|".join(PROCEDURAL_PATTERNS), re.IGNORECASE)


def parse_html_speeches(html: str, section_name: str, date: str,
                        title: str) -> list[dict]:
    """
    Parsea el HTML de un artículo del Congressional Record y extrae
    intervenciones individuales de oradores.
    """
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator="\n", strip=True)

    if not text or len(text) < 100:
        return []

    # Omitir artículos puramente procesales
    first_line = text.split("\n")[0].strip() if text else ""
    if PROCEDURAL_RE.match(first_line):
        return []

    # Buscar turnos de orador
    speeches = []
    matches = list(SPEAKER_RE.finditer(text))

    if not matches:
        # Sin oradores identificables → guardar como bloque si es sustancial
        clean_text = re.sub(r"\s+", " ", text).strip()
        if len(clean_text.split()) >= config.MIN_TOKENS:
            speeches.append({
                "speaker_raw": "UNKNOWN",
                "text": clean_text,
                "section": section_name,
                "date": date,
                "title": title,
            })
        return speeches

    # Segmentar por oradores
    for i, match in enumerate(matches):
        speaker = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        speech_text = text[start:end].strip()
        speech_text = re.sub(r"\s+", " ", speech_text)

        if len(speech_text.split()) < config.MIN_TOKENS:
            continue

        speeches.append({
            "speaker_raw": speaker,
            "text": speech_text,
            "section": section_name,
            "date": date,
            "title": title,
        })

    return speeches


# ══════════════════════════════════════════════════════════════════════════════
# DESCARGA DIRECTA — SIN API KEY
# Usa el ZIP central directory para descubrir archivos HTM,
# luego los descarga directamente desde govinfo.gov/content/pkg/
# ══════════════════════════════════════════════════════════════════════════════

GOVINFO_BASE = "https://www.govinfo.gov/content/pkg"

_session = None

def _get_session() -> requests.Session:
    """Sesión HTTP reutilizable con headers de navegador."""
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,*/*",
        })
    return _session


def _download_with_retry(url: str, timeout: int = 30,
                         max_retries: int = 3, binary: bool = False):
    """Descarga una URL con reintentos y backoff."""
    session = _get_session()
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 429:
                wait = 3 * (attempt + 1)
                log.debug(f"429 en {url}, esperando {wait}s")
                time.sleep(wait)
                continue
            if resp.status_code in (404, 403):
                return None
            resp.raise_for_status()
            return resp.content if binary else resp.text
        except requests.RequestException as e:
            log.debug(f"Error ({attempt+1}/{max_retries}) {url}: {e}")
            time.sleep(1.5 * (attempt + 1))
    return None


# ══════════════════════════════════════════════════════════════════════════════
# FASE 1: Descubrir archivos HTM via ZIP central directory
# ══════════════════════════════════════════════════════════════════════════════

def discover_htm_files(package_id: str, cache_dir: Path) -> list[str]:
    """
    Descubre los archivos HTM dentro de un paquete CREC descargando
    solo los últimos 200KB del ZIP (que contienen el central directory).
    Sin API key requerida.

    Retorna lista de nombres de archivo HTM (ej: 'CREC-2025-03-31-pt1-PgH1341.htm')
    """
    cache_file = cache_dir / f"htm_files_{package_id}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    zip_url = f"{GOVINFO_BASE}/{package_id}.zip"
    session = _get_session()

    # Obtener tamaño total del ZIP
    try:
        head = session.head(zip_url, timeout=15, allow_redirects=True)
        if head.status_code != 200:
            log.warning(f"ZIP no disponible para {package_id}: {head.status_code}")
            return []
        total_size = int(head.headers.get("content-length", 0))
    except requests.RequestException as e:
        log.warning(f"Error al verificar ZIP {package_id}: {e}")
        return []

    if total_size == 0:
        return []

    # Descargar solo los últimos 200KB (central directory del ZIP)
    tail_size = min(200_000, total_size)
    start = max(0, total_size - tail_size)
    try:
        resp = session.get(
            zip_url,
            headers={"Range": f"bytes={start}-{total_size - 1}"},
            timeout=30,
        )
        if resp.status_code not in (200, 206):
            log.warning(f"Range request falló para {package_id}: {resp.status_code}")
            return []
    except requests.RequestException as e:
        log.warning(f"Error descargando tail del ZIP {package_id}: {e}")
        return []

    # Buscar nombres de archivo HTM en el central directory
    htm_re = re.compile(
        rb"(" + package_id.encode() + rb"/html/" +
        package_id.encode() + rb"-pt1-Pg[HS][^\x00\r\n]{1,60}\.htm)"
    )
    matches = htm_re.findall(resp.content)
    # Extraer solo el nombre del archivo (sin el path del ZIP)
    files = sorted(set(
        m.decode("utf-8", errors="ignore").split("/")[-1]
        for m in matches
    ))

    # Filtrar FrontMatter y otros no-sustantivos
    files = [f for f in files if "FrontMatter" not in f]

    # Cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(files, f, ensure_ascii=False, indent=2)

    return files


# ══════════════════════════════════════════════════════════════════════════════
# FASE 2: Descargar y parsear HTMLs
# ══════════════════════════════════════════════════════════════════════════════

def download_and_parse_direct(packages: list[dict], max_issues: int,
                              leg_lookup: dict) -> list[dict]:
    """
    Pipeline completo SIN API key:
    1. Usa paquetes CREC cacheados (de sesión anterior)
    2. Descubre archivos HTM via ZIP central directory
    3. Descarga cada HTM directamente de govinfo.gov
    4. Parsea discursos y mapea a partido político
    """
    cache_dir = config.US_DATA_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    packages = packages[:max_issues]
    log.info(f"Procesando {len(packages)} dias de sesion...")

    all_speeches = []
    articles_ok = 0
    articles_skip = 0
    total_htm = 0

    for pkg in tqdm(packages, desc="Sesiones", ncols=80):
        package_id = pkg["packageId"]
        date = pkg.get("dateIssued", "")[:10]

        # Fase 1: Descubrir archivos HTM
        htm_files = discover_htm_files(package_id, cache_dir)
        if not htm_files:
            log.debug(f"Sin HTMs para {package_id}")
            continue

        # Separar House y Senate
        house_files = [f for f in htm_files if "PgH" in f]
        senate_files = [f for f in htm_files if "PgS" in f]
        total_htm += len(house_files) + len(senate_files)

        # Fase 2: Descargar y parsear cada HTM
        for section_name, files in [("House", house_files), ("Senate", senate_files)]:
            for htm_file in files:
                url = f"{GOVINFO_BASE}/{package_id}/html/{htm_file}"
                html = _download_with_retry(url)

                if not html or "Page Not Found" in html[:200]:
                    articles_skip += 1
                    continue

                speeches = parse_html_speeches(
                    html, section_name, date, htm_file
                )

                for speech in speeches:
                    party, full_name = resolve_party(
                        speech["speaker_raw"], leg_lookup,
                        chamber_hint=section_name
                    )
                    speech["party"] = party
                    speech["speaker_name"] = full_name
                    speech["id"] = str(uuid.uuid4())[:8]

                all_speeches.extend(speeches)
                articles_ok += 1

                # Throttle suave
                time.sleep(0.15)

        # Progreso parcial cada 10 paquetes
        pkg_idx = packages.index(pkg)
        if (pkg_idx + 1) % 10 == 0:
            log.info(
                f"  Progreso: {articles_ok} articulos OK, "
                f"{len(all_speeches)} discursos, "
                f"{articles_skip} omitidos"
            )

    log.info(f"HTMs descubiertos: {total_htm}")
    log.info(f"Articulos procesados: {articles_ok}, omitidos: {articles_skip}")
    log.info(f"Discursos extraidos: {len(all_speeches)}")

    return all_speeches


# ══════════════════════════════════════════════════════════════════════════════
# EXPORTACIÓN
# ══════════════════════════════════════════════════════════════════════════════

def save_speeches(speeches: list[dict], out_path: Path):
    """Guarda discursos en CSV."""
    import pandas as pd

    df = pd.DataFrame(speeches)
    if df.empty:
        log.warning("No se extrajeron discursos.")
        return

    # Normalizar partidos
    df["party"] = df["party"].replace({
        "Democrat": "Democrat",
        "Republican": "Republican",
        "Independent": "Independent",
    })

    # Estadísticas
    log.info(f"\n── Estadísticas del corpus US ──────────────")
    log.info(f"Total discursos:  {len(df):,}")
    party_counts = df["party"].value_counts()
    for party, count in party_counts.items():
        log.info(f"  {party}: {count:,}")

    section_counts = df["section"].value_counts()
    for sec, count in section_counts.items():
        log.info(f"  {sec}: {count:,}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8-sig")
    log.info(f"\nGuardado en: {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Descarga discursos del Congressional Record (EE.UU.)"
    )
    parser.add_argument("--max-issues", type=int, default=config.US_MAX_ISSUES,
                        help="Numero maximo de issues a procesar")
    args = parser.parse_args()

    log.info("==============================================")
    log.info("  DESCARGA: Congressional Record (2025)")
    log.info(f"  Max {args.max_issues} issues (sin API key)")
    log.info("==============================================")

    # 1. Legisladores
    leg_cache = config.US_DATA_DIR / "legislators.json"
    legislators = download_legislators(leg_cache)
    lookup = build_legislator_lookup(legislators)

    # 2. Cargar paquetes CREC cacheados
    cache_dir = config.US_DATA_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pkg_cache = cache_dir / "crec_packages_2025.json"

    if pkg_cache.exists():
        log.info(f"Paquetes CREC en cache: {pkg_cache}")
        with open(pkg_cache, "r", encoding="utf-8") as f:
            packages = json.load(f)
    else:
        log.error(
            "No hay paquetes CREC cacheados. "
            "Ejecute primero con acceso a la API de GovInfo para generar el cache."
        )
        # Generar lista minima basada en fechas conocidas del 119th Congress
        log.info("Generando lista de paquetes desde fechas conocidas...")
        from datetime import date as dt_date, timedelta
        packages = []
        start = dt_date(2025, 1, 3)
        end = dt_date(2025, 5, 17)  # hasta hoy
        d = start
        while d <= end:
            # Solo dias laborables (lun-vie)
            if d.weekday() < 5:
                pkg_id = f"CREC-{d.isoformat()}"
                packages.append({
                    "packageId": pkg_id,
                    "dateIssued": d.isoformat(),
                })
            d += timedelta(days=1)
        log.info(f"Generados {len(packages)} paquetes potenciales")

    log.info(f"Total paquetes disponibles: {len(packages)}")

    # 3. Descarga directa (sin API key)
    speeches = download_and_parse_direct(packages, args.max_issues, lookup)

    # 4. Exporta
    out_path = config.US_DATA_DIR / "speeches_raw.csv"
    save_speeches(speeches, out_path)


if __name__ == "__main__":
    main()

