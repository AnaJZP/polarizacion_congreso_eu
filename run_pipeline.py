#!/usr/bin/env python3
"""
run_pipeline.py — Ejecuta el pipeline completo en orden
========================================================
Uso:
    python run_pipeline.py                   # pipeline completo
    python run_pipeline.py --from 03         # desde el módulo 03
    python run_pipeline.py --only 04 05      # solo módulos específicos
    python run_pipeline.py --dry-run         # muestra el plan sin ejecutar
"""

import sys
import subprocess
import argparse
import logging
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO, datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

MODULES = [
    ("01", "modules/01_download_parlamint.py",  "Descarga ParlaMint-ES"),
    ("01b", "modules/01b_download_congress_us.py", "Descarga Congressional Record US"),
    ("03", "modules/03_extract_text.py",          "Extrae texto y metadatos"),
    ("04", "modules/04_preprocess.py",            "Preprocesa corpus"),
    ("05", "modules/05_topic_model.py",           "Topic modeling LDA"),
    ("06", "modules/06_sentiment_polarity.py",    "Análisis de polarización"),
    ("07", "modules/07_export_results.py",        "Exporta resultados"),
]


def run_module(script: str, extra_args: list = []) -> bool:
    cmd = [sys.executable, script] + extra_args
    log.info(f"→ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    if result.returncode != 0:
        log.error(f"El módulo {script} falló con código {result.returncode}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Ejecuta el pipeline corpus político")
    parser.add_argument("--from", dest="from_module", default="01",
                        help="Empieza desde el módulo N (01-07)")
    parser.add_argument("--only", nargs="+", default=None,
                        help="Ejecuta solo los módulos indicados")
    parser.add_argument("--dry-run", action="store_true",
                        help="Muestra el plan sin ejecutar")
    parser.add_argument("--no-spacy", action="store_true",
                        help="Pasa --no-spacy al módulo 04")
    args = parser.parse_args()

    # Selección de módulos
    if args.only:
        selected = [(n, s, d) for n, s, d in MODULES if n in args.only]
    else:
        selected = [(n, s, d) for n, s, d in MODULES if n >= args.from_module]

    log.info("══════════════════════════════════════════")
    log.info("  PIPELINE: Corpus Político ES-US")
    log.info("══════════════════════════════════════════")
    for n, script, desc in selected:
        log.info(f"  [{n}] {desc}")
    log.info("")

    if args.dry_run:
        log.info("(Modo dry-run: no se ejecuta nada)")
        return

    failed = []
    for n, script, desc in selected:
        log.info(f"══ Módulo {n}: {desc} ══")
        extra = []
        if n == "04" and args.no_spacy:
            extra = ["--no-spacy"]

        ok = run_module(script, extra)
        if not ok:
            failed.append(n)
            resp = input(f"\nMódulo {n} falló. ¿Continuar de todas formas? [s/N] ")
            if resp.lower() != "s":
                log.error("Pipeline interrumpido.")
                break
        log.info("")

    if not failed:
        log.info("✓ Pipeline completado exitosamente")
    else:
        log.warning(f"Pipeline terminado con errores en módulos: {failed}")


if __name__ == "__main__":
    main()
