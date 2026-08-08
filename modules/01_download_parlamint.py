"""
Módulo 01 — Descarga ParlaMint-ES desde CLARIN
===============================================
ParlaMint 5.0 incluye debates del Parlamento español (2015–2022),
con metadatos de partido, género, fecha y tipo de intervención.

Uso:
    python modules/01_download_parlamint.py
    python modules/01_download_parlamint.py --skip-download  # si ya tienes el zip
"""

import sys
import zipfile
import tarfile
import logging
import argparse
import requests
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


# ── Descarga con barra de progreso ──────────────────────────────────────────

def download_file(url: str, dest: Path, chunk_size: int = 1024 * 64) -> Path:
    """Descarga un archivo con barra de progreso. Retoma si ya existe parcialmente."""
    headers = {}
    existing = dest.stat().st_size if dest.exists() else 0
    if existing:
        headers["Range"] = f"bytes={existing}-"
        log.info(f"Retomando descarga desde {existing:,} bytes...")

    resp = requests.get(url, headers=headers, stream=True, timeout=30)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0)) + existing

    mode = "ab" if existing else "wb"
    with open(dest, mode) as f, tqdm(
        total=total, initial=existing, unit="B",
        unit_scale=True, desc=dest.name, ncols=80
    ) as bar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))
    return dest


# ── Descompresión selectiva ──────────────────────────────────────────────────

def extract_parlamint(archive_path: Path, out_dir: Path, years: list[int]) -> list[Path]:
    """
    Extrae solo los archivos TEI-XML del corpus español.
    Soporta tanto .zip como .tgz/.tar.gz.
    Filtra por año si se especifica.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = []

    suffix = archive_path.name.lower()
    if suffix.endswith(".zip"):
        return _extract_from_zip(archive_path, out_dir, years)
    elif suffix.endswith(".tgz") or suffix.endswith(".tar.gz"):
        return _extract_from_tgz(archive_path, out_dir, years)
    else:
        log.error(f"Formato no soportado: {archive_path.name}")
        return extracted


def _extract_from_zip(zip_path: Path, out_dir: Path, years: list[int]) -> list[Path]:
    """Extrae XML de archivo .zip"""
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist() if m.endswith(".xml")]
        log.info(f"Archivos XML en el zip: {len(members)}")

        for member in tqdm(members, desc="Extrayendo XML", ncols=80):
            if years:
                if not any(str(y) in member for y in years):
                    continue

            dest = out_dir / Path(member).name
            if dest.exists():
                continue

            with zf.open(member) as src, open(dest, "wb") as dst:
                dst.write(src.read())
            extracted.append(dest)

    log.info(f"Archivos extraídos: {len(extracted)}")
    return extracted


def _extract_from_tgz(tgz_path: Path, out_dir: Path, years: list[int]) -> list[Path]:
    """Extrae XML de archivo .tgz/.tar.gz"""
    extracted = []
    with tarfile.open(tgz_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".xml") and m.isfile()]
        log.info(f"Archivos XML en el tgz: {len(members)}")

        for member in tqdm(members, desc="Extrayendo XML", ncols=80):
            if years:
                if not any(str(y) in member.name for y in years):
                    continue

            dest = out_dir / Path(member.name).name
            if dest.exists():
                continue

            with tf.extractfile(member) as src:
                if src:
                    dest.write_bytes(src.read())
            extracted.append(dest)

    log.info(f"Archivos extraídos: {len(extracted)}")
    return extracted


# ── Alternativa: corpus de muestra desde GitHub ──────────────────────────────

SAMPLE_URLS = {
    # Muestras pequeñas del proyecto ParlaMint en GitHub (para pruebas)
    "README": "https://raw.githubusercontent.com/clarin-eric/ParlaMint/main/README.md",
}

def download_sample_metadata(out_dir: Path):
    """
    Descarga el README del proyecto para verificar conectividad
    y consultar la estructura de metadatos antes de descargar el corpus completo.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SAMPLE_URLS.items():
        dest = out_dir / f"parlamint_{name}.md"
        if dest.exists():
            log.info(f"Ya existe: {dest.name}")
            continue
        try:
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            dest.write_text(r.text, encoding="utf-8")
            log.info(f"Descargado: {dest.name}")
        except Exception as e:
            log.warning(f"No se pudo descargar {name}: {e}")


# ── Verifica la estructura del corpus extraído ───────────────────────────────

def verify_corpus(parlamint_dir: Path) -> dict:
    """Cuenta archivos por año y reporta estructura básica."""
    xml_files = list(parlamint_dir.glob("*.xml"))
    by_year = {}
    for f in xml_files:
        # Extrae año del nombre: ParlaMint-ES_2021-03-15.xml
        parts = f.stem.split("_")
        year = parts[-1][:4] if len(parts) > 1 else "unknown"
        by_year.setdefault(year, []).append(f)

    log.info("── Corpus ParlaMint-ES ──────────────────")
    log.info(f"Total archivos XML: {len(xml_files)}")
    for year in sorted(by_year):
        log.info(f"  {year}: {len(by_year[year])} sesiones")
    return by_year


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Descarga ParlaMint-ES")
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Omite la descarga si el zip ya existe localmente"
    )
    parser.add_argument(
        "--sample-only", action="store_true",
        help="Solo descarga metadatos de muestra (sin el corpus completo)"
    )
    args = parser.parse_args()

    # 1. Corpus local ya disponible
    if config.PARLAMINT_LOCAL_ZIP and Path(config.PARLAMINT_LOCAL_ZIP).exists():
        log.info(f"Usando zip local: {config.PARLAMINT_LOCAL_ZIP}")
        zip_path = Path(config.PARLAMINT_LOCAL_ZIP)

    elif args.sample_only:
        log.info("Modo muestra: descargando solo metadatos de referencia...")
        download_sample_metadata(config.PARLAMINT_DIR)
        return

    else:
        # Determina nombre de archivo según URL
        if config.PARLAMINT_ES_URL.endswith(".tgz") or ".tgz?" in config.PARLAMINT_ES_URL:
            archive_name = "ParlaMint-ES.tgz"
        else:
            archive_name = "ParlaMint-ES.tei.zip"
        zip_path = config.PARLAMINT_DIR / archive_name

        if zip_path.exists() and args.skip_download:
            log.info(f"Archivo ya existe, omitiendo descarga: {zip_path}")
        else:
            log.info("Descargando ParlaMint-ES desde CLARIN...")
            log.info(f"URL: {config.PARLAMINT_ES_URL}")
            log.info("(El archivo completo puede pesar varios GB — toma tiempo)")
            try:
                download_file(config.PARLAMINT_ES_URL, zip_path)
            except Exception as e:
                log.error(f"Error en descarga: {e}")
                log.info(
                    "Descarga manual: ve a https://www.clarin.si/repository/xmlui/handle/11356/2004"
                    f" y guarda el archivo en: {zip_path}"
                )
                return

    # 2. Extraer XML
    log.info("Extrayendo archivos XML...")
    extract_parlamint(zip_path, config.PARLAMINT_DIR, config.PARLAMINT_YEARS)

    # 3. Verificar
    verify_corpus(config.PARLAMINT_DIR)
    log.info(f"Corpus disponible en: {config.PARLAMINT_DIR}")


if __name__ == "__main__":
    main()
