"""
Módulo 02 — Descarga PDFs de la Gaceta Parlamentaria (México)
==============================================================
La Gaceta Parlamentaria de la Cámara de Diputados publica las versiones
estenográficas de cada sesión en PDF de acceso libre.

Las URLs siguen el patrón:
  https://gaceta.diputados.gob.mx/PDF/{legislatura}/{año}/{mes}/{fecha}-{tipo}.pdf

Uso:
    python modules/02_download_diputados.py
    python modules/02_download_diputados.py --year 2023 --max 30
    python modules/02_download_diputados.py --list-only  # solo lista sin descargar
"""

import sys
import re
import time
import logging
import argparse
import requests
from pathlib import Path
from datetime import datetime, timedelta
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

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; academic-research-bot/1.0; "
        "corpus-nlp-sociologia)"
    )
}


# ── Construcción de URLs ──────────────────────────────────────────────────────

def build_pdf_urls_for_year(year: int, legislatura: str = "LXV") -> list[dict]:
    """
    Genera la lista de URLs potenciales de PDFs para un año.
    La Gaceta publica PDFs con nombres del tipo: 20230315-I-1.pdf
    donde I = primer documento del día, II = segundo, etc.
    """
    urls = []
    # Período ordinario: Sep-Dic y Feb-Abr (períodos ordinarios)
    # Período extraordinario: resto del año
    start = datetime(year, 1, 10)
    end = datetime(year, 12, 20)
    current = start

    while current <= end:
        date_str = current.strftime("%Y%m%d")
        # La Gaceta publica varios documentos por día
        for suffix in ["I-1", "II-1", "III-1", "IV-1"]:
            url = f"{config.MX_BASE_URL}/PDF/{legislatura}/{year}/{date_str}-{suffix}.pdf"
            urls.append({
                "url": url,
                "date": current.strftime("%Y-%m-%d"),
                "year": year,
                "legislatura": legislatura,
                "filename": f"MX_{legislatura}_{date_str}_{suffix}.pdf"
            })
        current += timedelta(days=1)

    return urls


def get_index_page_urls(year: int) -> list[dict]:
    """
    Intenta obtener URLs reales desde el índice de la Gaceta.
    Más confiable que generar URLs por fecha.
    """
    # Intenta múltiples patrones de URL del índice
    index_urls = [
        f"{config.MX_BASE_URL}/black/cat.php?tipo=&anio={year}",
        f"{config.MX_BASE_URL}/Gaceta/{year}/",
        f"{config.MX_BASE_URL}/SIL/Legislaturas/{config.MX_LEGISLATURA}/{year}/",
    ]
    found = []

    for index_url in index_urls:
        try:
            resp = requests.get(index_url, headers=HEADERS, timeout=20)
            if resp.status_code != 200:
                continue
            soup = BeautifulSoup(resp.text, "lxml")

            for a in soup.find_all("a", href=True):
                href = a["href"]
                if ".pdf" in href.lower():
                    full_url = href if href.startswith("http") else config.MX_BASE_URL + href
                    date_match = re.search(r"(\d{8})", href)
                    date_str = date_match.group(1) if date_match else "unknown"

                    found.append({
                        "url": full_url,
                        "date": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}",
                        "year": year,
                        "filename": f"MX_{Path(href).name}",
                        "title": a.get_text(strip=True)[:80]
                    })

            if found:
                log.info(f"Encontrados {len(found)} PDFs en índice de {year}")
                return found

        except Exception as e:
            log.debug(f"No se pudo leer {index_url}: {e}")
            continue

    log.warning(f"No se pudo leer ningún índice para {year}. Usando URLs generadas por fecha (sin filtro de keywords).")
    fallback = build_pdf_urls_for_year(year)
    for entry in fallback:
        entry["_generated"] = True
    return fallback


# ── Filtrado por palabras clave ───────────────────────────────────────────────

def filter_by_keywords(urls: list[dict], keywords: list[str]) -> list[dict]:
    """Filtra entradas donde el título contiene alguna palabra clave.
    Las entradas generadas (sin título real) se pasan sin filtrar."""
    if not keywords:
        return urls
    kw_lower = [k.lower() for k in keywords]
    filtered = [
        u for u in urls
        if u.get("_generated") or any(k in u.get("title", "").lower() for k in kw_lower)
    ]
    log.info(f"Filtrado por keywords: {len(urls)} -> {len(filtered)} URLs")
    return filtered


# ── Descarga ──────────────────────────────────────────────────────────────────

def download_pdf(entry: dict, out_dir: Path, delay: float = 1.0) -> Path | None:
    """Descarga un PDF individual. Retorna la ruta o None si falla."""
    dest = out_dir / entry["filename"]
    if dest.exists() and dest.stat().st_size > 1024:
        log.debug(f"Ya existe: {dest.name}")
        return dest

    try:
        resp = requests.get(entry["url"], headers=HEADERS, timeout=30, stream=True)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()

        # Verificar que sea PDF real
        content_type = resp.headers.get("content-type", "")
        if "pdf" not in content_type and not resp.content[:4] == b"%PDF":
            return None

        dest.write_bytes(resp.content)
        time.sleep(delay)  # Respeta el servidor
        return dest

    except Exception as e:
        log.debug(f"Error descargando {entry['url']}: {e}")
        return None


def download_batch(
    entries: list[dict],
    out_dir: Path,
    max_files: int | None = None,
    delay: float = 1.5
) -> list[Path]:
    """Descarga un lote de PDFs con barra de progreso."""
    out_dir.mkdir(parents=True, exist_ok=True)

    if max_files:
        entries = entries[:max_files]

    downloaded = []
    failed = 0

    for entry in tqdm(entries, desc="Descargando PDFs", ncols=80):
        path = download_pdf(entry, out_dir, delay=delay)
        if path:
            downloaded.append(path)
        else:
            failed += 1

    log.info(f"Descarga completa: {len(downloaded)} OK, {failed} no disponibles")
    return downloaded


# ── Reporte ───────────────────────────────────────────────────────────────────

def generate_download_report(out_dir: Path) -> dict:
    """Genera un resumen de los PDFs descargados."""
    pdfs = list(out_dir.glob("MX_*.pdf"))
    by_year = {}
    total_mb = 0

    for pdf in pdfs:
        size_mb = pdf.stat().st_size / 1_048_576
        total_mb += size_mb
        year = pdf.stem.split("_")[2][:4] if "_" in pdf.stem else "unknown"
        by_year.setdefault(year, []).append(pdf)

    log.info("── Corpus México — Resumen ──────────────")
    log.info(f"Total PDFs: {len(pdfs)} ({total_mb:.1f} MB)")
    for year in sorted(by_year):
        log.info(f"  {year}: {len(by_year[year])} archivos")

    return {"total": len(pdfs), "by_year": by_year, "total_mb": round(total_mb, 1)}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Descarga PDFs Gaceta MX")
    parser.add_argument("--year", type=int, action="append", dest="years",
                        help="Año(s) a descargar (puede repetirse: --year 2022 --year 2023)")
    parser.add_argument("--max", type=int, default=None,
                        help="Número máximo de PDFs (default: config.MX_MAX_PDFS)")
    parser.add_argument("--list-only", action="store_true",
                        help="Solo lista las URLs sin descargar")
    parser.add_argument("--delay", type=float, default=1.5,
                        help="Segundos entre peticiones (default: 1.5)")
    args = parser.parse_args()

    years = args.years or config.MX_YEARS
    max_files = args.max or config.MX_MAX_PDFS

    all_entries = []
    for year in years:
        log.info(f"Obteniendo índice para {year}...")
        entries = get_index_page_urls(year)
        if config.MX_KEYWORDS:
            entries = filter_by_keywords(entries, config.MX_KEYWORDS)
        all_entries.extend(entries)

    log.info(f"Total URLs candidatas: {len(all_entries)}")

    if args.list_only:
        for e in all_entries[:20]:
            print(f"  [{e['date']}] {e['url']}")
        if len(all_entries) > 20:
            print(f"  ... y {len(all_entries)-20} más")
        return

    # Descarga
    downloaded = download_batch(
        all_entries,
        out_dir=config.RAW_PDF_DIR,
        max_files=max_files,
        delay=args.delay
    )

    # Reporte final
    generate_download_report(config.RAW_PDF_DIR)

    if downloaded:
        log.info(f"PDFs disponibles en: {config.RAW_PDF_DIR}")
    else:
        log.warning(
            "No se descargó ningún PDF. Posibles causas:\n"
            "  - El índice de la Gaceta tiene una estructura diferente\n"
            "  - Las URLs generadas no corresponden a sesiones reales\n"
            "  → Descarga manual: https://gaceta.diputados.gob.mx"
        )


if __name__ == "__main__":
    main()
