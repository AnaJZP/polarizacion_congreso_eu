# Discursive Polarization in the United States Congress (2025)
*Polarización discursiva en el Congreso de Estados Unidos en 2025*

## Description
This repository contains the code and reproducibility materials for the article submitted to the journal *Universitas — Revista de Ciencias Sociales y Humanas*.

The study analyzes discursive polarization in the 119th United States Congress (2025) using Natural Language Processing (NLP) techniques applied to the Congressional Record. It combines:
- Latent Dirichlet Allocation (LDA) topic modeling
- Lexicon-based sentiment analysis
- A Compound Polarization Index (CPI/IP) measuring adversariality and adversative heteroglossia

## Key Findings
- Democrats show higher compound polarization (IP=2.42) than Republicans (IP=1.88)
- This pattern is robust across different word-count thresholds, weight specifications, and LDA configurations
- The difference persists at the legislator level (cluster bootstrap p<0.001)

## Repository Structure
```
├── config.py                    # Global configuration parameters
├── run_pipeline.py              # Pipeline orchestrator
├── requirements.txt             # Python dependencies
├── modules/
│   ├── 01b_download_congress_us.py   # Congressional Record downloader
│   ├── 03_extract_text.py            # Text extraction & unification
│   ├── 04_preprocess.py              # Tokenization, lemmatization, filtering
│   ├── 05_topic_model.py             # LDA topic modeling
│   ├── 06_sentiment_polarity.py      # Sentiment & polarization metrics
│   ├── 07_export_results.py          # Tables & figures for the article
│   ├── 08_robustness_analyses.py     # Robustness & sensitivity analyses
│   └── 09_human_validation.py        # Human validation sample & metrics
├── lexicons/
│   ├── sentiment_en.csv              # English sentiment lexicon
│   ├── adversariality_en.csv         # Adversarial terms list
│   ├── heteroglossia_en.csv          # Heteroglossia markers
│   └── parliamentary_stopwords_en.txt # Parliamentary stopwords
├── outputs/
│   ├── tables/                       # Result CSVs (01-23)
│   └── figures/                      # Visualization PNGs
└── data/                             # (gitignored) Raw & processed data
```

## Reproducing the Analysis
```bash
# 1. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 2. Download corpus (requires internet)
python run_pipeline.py --only 01b

# 3. Process and analyze
python run_pipeline.py --from 03

# 4. Run robustness analyses
python modules/08_robustness_analyses.py
```

## Data
The corpus is sourced from the Congressional Record via GovInfo.gov API. Raw data is not included due to size (~50MB) but can be reproduced using the download scripts.

## Citation
```bibtex
@article{jimenez2025polarizacion,
  title={Polarización discursiva en el Congreso de Estados Unidos en 2025},
  author={Jiménez Preciado, Ana Lorena},
  institution={Escuela Superior de Economía, Instituto Politécnico Nacional},
  journal={Universitas — Revista de Ciencias Sociales y Humanas},
  year={2025},
  note={Under review}
}
```

## Author
**Ana Lorena Jiménez Preciado**
Escuela Superior de Economía — Instituto Politécnico Nacional

## License
CC BY 4.0. See [LICENSE](LICENSE).
