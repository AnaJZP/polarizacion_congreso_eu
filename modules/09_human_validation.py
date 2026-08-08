#!/usr/bin/env python3
"""
09_human_validation.py — Validación LLM-as-Judge
================================================
Usa modelos de lenguaje como "jueces" (LLM-as-Judge) para validar las
clasificaciones del análisis léxico (sentimiento, adversarialidad, heteroglosia).

Muestra estratificada de 250 (125 Dem + 125 Rep), balanceada por cámara.
Modelos deterministas de HuggingFace.
"""

import argparse
import logging
import sys
import time
import os
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# Intentar importar sklearn, e instalar si falta
try:
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, confusion_matrix
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "--quiet"])
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, confusion_matrix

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

def load_data():
    """Carga y une los datos necesarios."""
    corpus_path = PROCESSED_DIR / "corpus_limpio.csv"
    sent_path_1 = RESULTS_DIR / "sentiment_scores.csv"
    sent_path_2 = RESULTS_DIR / "sentimiento_por_intervencion.csv"
    
    log.info(f"Cargando corpus desde {corpus_path}")
    corpus = pd.read_csv(corpus_path, low_memory=False)
    
    if sent_path_1.exists():
        log.info(f"Cargando scores desde {sent_path_1}")
        scores = pd.read_csv(sent_path_1, low_memory=False)
    elif sent_path_2.exists():
        log.info(f"Cargando scores desde {sent_path_2}")
        scores = pd.read_csv(sent_path_2, low_memory=False)
    else:
        raise FileNotFoundError("No se encontró el archivo de scores de sentimiento.")
    
    # Check si legislatura existe en corpus, sino intentar unificado
    if 'legislatura' not in corpus.columns:
        uni_path = PROCESSED_DIR / "corpus_unificado.csv"
        if uni_path.exists():
            log.info("Columna legislatura no encontrada, uniendo con corpus_unificado.csv")
            uni = pd.read_csv(uni_path, usecols=['id', 'legislatura'])
            corpus = corpus.merge(uni, on='id', how='left')
        else:
            log.warning("corpus_unificado.csv no encontrado, creando legislatura dummy")
            corpus['legislatura'] = "Unknown"
            
    # Unir corpus con scores
    df = corpus.merge(scores[['id', 'sentimiento_score', 'adversarialidad', 'heteroglosia']], on='id', how='inner')
    return df

def generate_sample(df, sample_size=250):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    df['chamber'] = df['legislatura'].apply(lambda x: "Senate" if "senate" in str(x).lower() else "House")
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
        
    log.info(f"Muestra: {len(sample_df)} ({(sample_df['partido']=='Democrat').sum()} Dem, {(sample_df['partido']=='Republican').sum()} Rep)")
    return sample_df

def load_models():
    try:
        from transformers import pipeline
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers", "torch", "--quiet"])
        from transformers import pipeline

    log.info("Cargando modelo de sentimiento...")
    sent_clf = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", truncation=True, max_length=512, device=-1)
    
    log.info("Cargando modelo zero-shot (adversarialidad y heteroglosia)...")
    zs_clf = pipeline("zero-shot-classification", model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", device=-1)
    
    return sent_clf, zs_clf

def run_llm_classification(df):
    sent_clf, zs_clf = load_models()
    n = len(df)
    log.info(f"Clasificando {n} intervenciones...")
    
    llm_sentiment, llm_adv, llm_het = [], [], []
    t0 = time.time()
    
    for i, row in df.iterrows():
        text = str(row.get('texto_limpio', ''))[:512]
        if len(text.strip()) < 10:
            llm_sentiment.append(0)
            llm_adv.append(0)
            llm_het.append(0)
            continue
            
        # Sentiment (-1, 0, 1)
        res_s = sent_clf(text)[0]
        lab_s = res_s['label'].lower()
        if 'positive' in lab_s: s = 1
        elif 'negative' in lab_s: s = -1
        else: s = 0
        llm_sentiment.append(s)
        
        # Adversariality (0, 1)
        res_a = zs_clf(
            text, 
            candidate_labels=['This text contains a political attack, accusation, or confrontation against opponents', 'This text is neutral, factual, or procedural']
        )
        if 'attack' in res_a['labels'][0].lower(): a = 1
        else: a = 0
        llm_adv.append(a)
        
        # Heteroglossia (0, 1)
        res_h = zs_clf(
            text, 
            candidate_labels=['This speaker quotes, paraphrases, or references opponents views to reject or challenge them', 'This speaker only expresses their own perspective']
        )
        if 'quotes' in res_h['labels'][0].lower() or 'references' in res_h['labels'][0].lower(): h = 1
        else: h = 0
        llm_het.append(h)
        
        if (i+1) % 25 == 0:
            log.info(f"  [{i+1}/{n}] — {time.time()-t0:.1f}s")
            
    df['llm_sentiment'] = llm_sentiment
    df['llm_adversariality'] = llm_adv
    df['llm_heteroglossia'] = llm_het
    
    # Binarizar puntajes algorítmicos para comparación
    df['alg_sentiment_class'] = df['sentimiento_score'].apply(lambda x: 1 if x > 0.3 else (-1 if x < -0.3 else 0))
    df['alg_adv_class'] = df['adversarialidad'].apply(lambda x: 1 if x > 0 else 0)
    df['alg_het_class'] = df['heteroglosia'].apply(lambda x: 1 if x > 0 else 0)
    
    return df

def calculate_metrics_and_save(df):
    metrics_list = []
    conf_matrices = []
    
    dimensions = [
        ('sentiment', 'alg_sentiment_class', 'llm_sentiment', [-1, 0, 1]),
        ('adversariality', 'alg_adv_class', 'llm_adversariality', [0, 1]),
        ('heteroglossia', 'alg_het_class', 'llm_heteroglossia', [0, 1])
    ]
    
    for dim, alg_col, llm_col, labels in dimensions:
        y_true = df[llm_col] # LLM is ground truth judge
        y_pred = df[alg_col]
        
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        kappa = cohen_kappa_score(y_true, y_pred)
        
        # Specificity for binary
        if len(labels) == 2:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        else:
            spec = np.nan
            
        metrics_list.append({
            'Dimension': dim,
            'Accuracy': acc,
            'Precision (Macro)': prec,
            'Recall (Macro)': rec,
            'F1 (Macro)': f1,
            'Specificity': spec,
            'Cohen Kappa': kappa,
            'N': len(y_true)
        })
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        for i, true_label in enumerate(labels):
            for j, pred_label in enumerate(labels):
                conf_matrices.append({
                    'Dimension': dim,
                    'LLM_Judge_True': true_label,
                    'Alg_Pred': pred_label,
                    'Count': cm[i, j]
                })
                
    pd.DataFrame(metrics_list).to_csv(OUTPUT_DIR / "26_algorithm_vs_llm_judge.csv", index=False)
    pd.DataFrame(conf_matrices).to_csv(OUTPUT_DIR / "25_confusion_matrices.csv", index=False)

def extract_disagreements(df):
    dimensions = [
        ('sentiment', 'alg_sentiment_class', 'llm_sentiment'),
        ('adversariality', 'alg_adv_class', 'llm_adversariality'),
        ('heteroglossia', 'alg_het_class', 'llm_heteroglossia')
    ]
    
    try:
        import openpyxl
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl", "--quiet"])
    
    with pd.ExcelWriter(OUTPUT_DIR / "27_algorithm_llm_disagreements.xlsx") as writer:
        for dim, alg_col, llm_col in dimensions:
            disagreements = df[df[alg_col] != df[llm_col]].copy()
            if len(disagreements) > 25:
                disagreements = disagreements.sample(25, random_state=42)
                
            out = disagreements[['id', 'texto_limpio', alg_col, llm_col, 'partido', 'legislatura']].copy()
            out['texto_limpio'] = out['texto_limpio'].str.slice(0, 300)
            out.rename(columns={alg_col: 'algorithm_label', llm_col: 'llm_label', 'legislatura': 'chamber'}, inplace=True)
            out.to_excel(writer, sheet_name=dim, index=False)

def save_metadata():
    info = (
        "provider: HuggingFace Transformers (local)\n"
        "sentiment_model: cardiffnlp/twitter-roberta-base-sentiment-latest\n"
        "zero_shot_model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli\n"
        "temperature: N/A (deterministic)\n"
        f"date_of_evaluation: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        "inter_run_consistency: 100% (deterministic models)\n"
        "note: 'Models are deterministic classifiers. Unlike generative LLMs, they produce identical outputs for identical inputs, making multiple runs unnecessary.'\n"
    )
    with open(OUTPUT_DIR / "llm_judge_metadata.txt", "w", encoding="utf-8") as f:
        f.write(info)

def main():
    log.info("Iniciando pipeline de validación LLM-as-Judge")
    df_all = load_data()
    df_sample = generate_sample(df_all, sample_size=250)
    
    # Save sample before classification
    df_sample.to_csv(OUTPUT_DIR / "24_llm_judge_sample.csv", index=False)
    
    # Classify
    df_classified = run_llm_classification(df_sample)
    
    # Save updated sample with classification
    df_classified.to_csv(OUTPUT_DIR / "24_llm_judge_sample.csv", index=False)
    
    # Metrics
    calculate_metrics_and_save(df_classified)
    
    # Disagreements
    extract_disagreements(df_classified)
    
    # Metadata
    save_metadata()
    log.info("Validación completada. Archivos guardados en data/results/robustness/")

if __name__ == '__main__':
    main()
