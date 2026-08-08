#!/usr/bin/env python3
"""08_robustness_analyses.py — Análisis de robustez para revisores"""

import argparse
import logging
import sys
import os
from pathlib import Path
import time
import re
import warnings

import pandas as pd
import numpy as np
from scipy import stats

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import statsmodels.api as sm
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel
    from gensim.models.coherencemodel import CoherenceModel
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False

warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
RESULTS_DIR = DATA_DIR / 'results'
OUTPUT_DIR = RESULTS_DIR / 'robustness'
FIGURES_DIR = OUTPUT_DIR / 'figures'

# ----------------- DICTIONARIES AND CONSTANTS -----------------

LEXICON_EN = {
    'agreement': 1, 'progress': 2, 'benefit': 2, 'good': 1, 'great': 2,
    'commitment': 1, 'cooperation': 2, 'democracy': 1, 'development': 2,
    'dialogue': 2, 'dignity': 2, 'education': 1, 'effective': 1, 'efficient': 1,
    'equity': 2, 'hope': 2, 'successful': 2, 'strength': 1, 'guarantee': 1,
    'justice': 2, 'freedom': 2, 'liberty': 2, 'achievement': 2, 'improvement': 2,
    'opportunity': 1, 'peace': 2, 'protection': 1, 'recognition': 1,
    'reform': 1, 'respect': 2, 'security': 1, 'solidarity': 2,
    'transparency': 2, 'unity': 1, 'bipartisan': 2, 'prosperity': 2,
    'innovation': 1, 'safety': 1, 'support': 1, 'solution': 1,
    'abuse': -2, 'threat': -2, 'attack': -2, 'authoritarianism': -3,
    'chaos': -2, 'censorship': -2, 'corruption': -3, 'crisis': -2,
    'damage': -2, 'deficiency': -1, 'crime': -2, 'inequality': -2,
    'disorder': -2, 'destruction': -3, 'deterioration': -2, 'discrimination': -2,
    'error': -1, 'scandal': -2, 'exclusion': -2, 'exploitation': -2,
    'failure': -2, 'fraud': -3, 'egregious': -3, 'illegal': -2,
    'impunity': -3, 'unconstitutional': -2, 'injustice': -2,
    'manipulation': -2, 'lie': -2, 'negligence': -2, 'oppression': -3,
    'danger': -2, 'poverty': -2, 'problem': -1, 'rejection': -1,
    'repression': -3, 'risk': -1, 'betrayal': -3, 'violation': -2,
    'violence': -3, 'reckless': -2, 'radical': -2, 'wasteful': -2,
    'harmful': -2, 'devastating': -3, 'outrageous': -2,
}

ADVERSARIAL_TERMS_EN = {
    'liar', 'corrupt', 'traitor', 'hypocrite', 'irresponsible',
    'incompetent', 'failed', 'shameful', 'unacceptable', 'deplorable',
    'criminal', 'extremist', 'fascist', 'socialist', 'radical',
    'demagogue', 'opportunist', 'fraud', 'dictator', 'tyrant',
    'disgraceful', 'pathetic', 'reckless', 'dangerous', 'dishonest',
}

HETEROGLOSSIA_MARKERS_EN = [
    r'\b(they|them|the other side|my colleagues on the other side|the opposition|the administration)\b',
    r'\b(they claim|they say|they argue|they pretend|they want us to believe)\b',
    r'\b(instead of|rather than|contrary to|as opposed to|unlike)\b',
]
HETEROGLOSSIA_RE_EN = re.compile('|'.join(HETEROGLOSSIA_MARKERS_EN), re.IGNORECASE)

CUSTOM_STOPWORDS_EN = {
    'mr', 'mrs', 'ms', 'speaker', 'chairman', 'chairwoman', 'president',
    'senator', 'representative', 'gentleman', 'gentlewoman', 'colleague',
    'congress', 'house', 'senate', 'chamber', 'bill', 'act', 'amendment',
    'resolution', 'motion', 'vote', 'yield', 'reclaiming', 'time',
    'madam', 'clerk', 'objection', 'order', 'quorum', 'pursuant'
}

def compute_sentiment_en(text):
    if not isinstance(text, str):
        return 0, 0, 0, 0
    words = re.findall(r'\b[a-z]+\b', text.lower())
    n = len(words) if words else 1
    sent_scores = [LEXICON_EN.get(w, 0) for w in words]
    total_sent = sum(sent_scores)
    sent_norm = round(total_sent / n * 100, 4)
    adv_count = sum(1 for w in words if w in ADVERSARIAL_TERMS_EN)
    adv_density = round(adv_count / n * 1000, 4)
    hetero_count = len(HETEROGLOSSIA_RE_EN.findall(text))
    hetero_density = round(hetero_count / n * 1000, 4)
    polarizacion = round(abs(sent_norm) * 0.4 + adv_density * 0.4 + hetero_density * 0.2, 4)
    return sent_norm, adv_density, hetero_density, polarizacion

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    return ' '.join(text.split())

def save_dataframe(df, filename):
    path = OUTPUT_DIR / filename
    if filename.endswith('.csv'):
        df.to_csv(path, index=False, encoding='utf-8-sig')
    elif filename.endswith('.xlsx'):
        try:
            df.to_excel(path, index=False)
        except ImportError:
            df.to_csv(path.with_suffix('.csv'), index=False, encoding='utf-8-sig')

def load_data(filename):
    path = PROCESSED_DIR / filename
    if not path.exists():
        path = RESULTS_DIR / filename
    if path.exists():
        return pd.read_csv(path, encoding='utf-8-sig')
    logging.warning(f"File not found: {path}")
    return pd.DataFrame()

# ----------------- ANALYSES -----------------

def run_corpus_diagnostics():
    logging.info("Running Analysis 1: Corpus Diagnostics")
    df_unificado = load_data('corpus_unificado.csv')
    df_limpio = load_data('corpus_limpio.csv')
    
    if df_unificado.empty or df_limpio.empty:
        return
    
    df_limpio = df_limpio.merge(df_unificado[['id', 'legislatura']], on='id', how='left')
    
    # 01_corpus_by_party.csv
    by_party = df_limpio.groupby('partido').agg(
        n_interventions=('id', 'count'),
        n_speakers=('orador', 'nunique'),
        total_words=('num_palabras', 'sum'),
        mean_words=('num_palabras', 'mean'),
        median_words=('num_palabras', 'median')
    ).reset_index()
    save_dataframe(by_party, '01_corpus_by_party.csv')
    
    # 01_corpus_by_chamber.csv
    by_chamber = df_limpio.groupby('legislatura').agg(
        n_interventions=('id', 'count'),
        n_speakers=('orador', 'nunique'),
        total_words=('num_palabras', 'sum')
    ).reset_index()
    # Party distribution per chamber
    party_chamber = pd.crosstab(df_limpio['legislatura'], df_limpio['partido'])
    by_chamber = by_chamber.merge(party_chamber, on='legislatura')
    save_dataframe(by_chamber, '01_corpus_by_chamber.csv')
    
    # 01_corpus_by_month.csv
    if 'fecha' in df_limpio.columns:
        df_limpio['month'] = pd.to_datetime(df_limpio['fecha']).dt.to_period('M').astype(str)
        by_month = df_limpio.groupby('month').agg(total=('id', 'count')).reset_index()
        party_month = pd.crosstab(df_limpio['month'], df_limpio['partido']).reset_index()
        by_month = by_month.merge(party_month, on='month')
        save_dataframe(by_month, '01_corpus_by_month.csv')
        
    # 01_corpus_by_speaker.csv
    by_speaker = df_limpio.groupby('orador').agg(n_interventions=('id', 'count')).reset_index()
    stats_speaker = by_speaker['n_interventions'].describe(percentiles=[.25, .75, .90, .95]).to_frame().T
    top_10 = by_speaker.nlargest(10, 'n_interventions')
    stats_speaker.to_csv(OUTPUT_DIR / '01_corpus_by_speaker_stats.csv', index=False)
    save_dataframe(top_10, '01_corpus_by_speaker_top10.csv')
    
    with open(OUTPUT_DIR / '01_corpus_summary.txt', 'w', encoding='utf-8') as f:
        f.write(f"Total interventions before filtering: {len(df_unificado)}\n")
        f.write(f"Total interventions after filtering: {len(df_limpio)}\n")
        f.write(f"Unique speakers: {df_limpio['orador'].nunique()}\n")
        f.write(f"Total words: {df_limpio['num_palabras'].sum()}\n")

def run_threshold_sensitivity():
    logging.info("Running Analysis 2: Threshold Sensitivity")
    df_unificado = load_data('corpus_unificado.csv')
    df_sent = load_data('sentimiento_por_intervencion.csv')
    df_topics = load_data('matriz_doc_topic.csv')
    
    if df_unificado.empty or df_sent.empty:
        return
        
    df_sent = df_sent.merge(df_topics[['id', 'topic_2']], on='id', how='left') if not df_topics.empty else df_sent
    if 'topic_2' not in df_sent.columns:
        df_sent['topic_2'] = np.nan
        
    results = []
    
    for th in [40, 60, 80, 100]:
        if th == 40:
            df_40_59 = df_unificado[(df_unificado['num_palabras'] >= 40) & (df_unificado['num_palabras'] < 60)].copy()
            if not df_40_59.empty:
                df_40_59['texto_limpio'] = df_40_59['texto'].apply(clean_text)
                sent_results = df_40_59['texto_limpio'].apply(compute_sentiment_en)
                df_40_59['sentimiento_score'] = [r[0] for r in sent_results]
                df_40_59['adversarialidad'] = [r[1] for r in sent_results]
                df_40_59['heteroglosia'] = [r[2] for r in sent_results]
                df_40_59['polarizacion_index'] = [r[3] for r in sent_results]
                df_40_59['abs_sent'] = df_40_59['sentimiento_score'].abs()
                df_40_59['topic_2'] = np.nan
                
                df_th = pd.concat([df_sent[df_sent['num_palabras'] >= 60], df_40_59])
            else:
                df_th = df_sent[df_sent['num_palabras'] >= 40]
        else:
            df_th = df_sent[df_sent['num_palabras'] >= th].copy()
            
        df_th['abs_sent'] = df_th['sentimiento_score'].abs()
        
        agg = df_th.groupby('partido').agg(
            n_interventions=('id', 'count'),
            n_speakers=('orador', 'nunique'),
            sentiment_mean=('sentimiento_score', 'mean'),
            abs_sentiment_mean=('abs_sent', 'mean'),
            adversariality_mean=('adversarialidad', 'mean'),
            heteroglossia_mean=('heteroglosia', 'mean'),
            ip_mean=('polarizacion_index', 'mean'),
            topic2_mean=('topic_2', 'mean')
        ).reset_index()
        agg['threshold'] = th
        results.append(agg)
        
    final_res = pd.concat(results, ignore_index=True)
    save_dataframe(final_res, '02_threshold_sensitivity.csv')

def run_lda_specification():
    logging.info("Running Analysis 3: LDA Specification")
    with open(OUTPUT_DIR / '03_lda_specification.txt', 'w', encoding='utf-8') as f:
        f.write("LDA Parameters:\n")
        f.write("Library: gensim\n")
        f.write("Dictionary filter: no_below=5, no_above=0.7, keep_n=20000\n")
        f.write("Model: alpha='auto', eta='auto', eval_every=None, passes=30\n")
        f.write("Base random_state: 42\n")
        f.write("Base num_topics: 8\n")
        f.write("Custom stopwords: Mr, Mrs, Speaker, Chairman, etc.\n")

def prepare_lda_corpus(df_tokens):
    """Parse space-separated token strings into lists and build gensim corpus."""
    texts = []
    for tok_str in df_tokens['tokens'].fillna(''):
        tokens = str(tok_str).split()
        texts.append(tokens)
    
    dictionary = Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.7, keep_n=20000)
    corpus = [dictionary.doc2bow(text) for text in texts]
    return dictionary, corpus, texts

def run_k_selection():
    logging.info("Running Analysis 4: K Selection")
    if not HAS_GENSIM:
        logging.error("gensim not installed. Skipping K selection.")
        return
        
    df_tokens = load_data('corpus_tokens.csv')
    if df_tokens.empty:
        return
        
    dictionary, corpus, texts = prepare_lda_corpus(df_tokens)
    
    results = []
    ks = range(4, 13)
    for k in ks:
        logging.info(f"Training LDA with K={k}")
        model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=k, random_state=42,
                         passes=30, alpha='auto', eta='auto', eval_every=None)
        coherence_model = CoherenceModel(model=model, texts=texts, dictionary=dictionary, coherence='c_v')
        cv = coherence_model.get_coherence()
        results.append({
            'k': k, 'coherence_cv': cv, 'perplexity': model.log_perplexity(corpus),
            'random_state': 42, 'passes': 30, 'iterations': 50, 'vocabulary_size': len(dictionary)
        })
        
    res_df = pd.DataFrame(results)
    save_dataframe(res_df, '03_lda_k_selection.csv')
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 6))
        plt.plot(res_df['k'], res_df['coherence_cv'], marker='o')
        plt.title('LDA Coherence by number of topics (K)')
        plt.xlabel('Number of topics (K)')
        plt.ylabel('Coherence (c_v)')
        plt.grid(True)
        plt.savefig(FIGURES_DIR / 'fig_lda_coherence.png')
        plt.close()

def run_seed_stability():
    logging.info("Running Analysis 5: Seed Stability")
    if not HAS_GENSIM:
        logging.error("gensim not installed. Skipping seed stability.")
        return
        
    df_tokens = load_data('corpus_tokens.csv')
    if df_tokens.empty:
        return
        
    dictionary, corpus, texts = prepare_lda_corpus(df_tokens)
    seeds = [42, 123, 2025, 31415, 27182]
    
    base_topics = None
    results = []
    topic_words_by_seed = {}
    
    for seed in seeds:
        logging.info(f"Training LDA with seed={seed}")
        model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=8, random_state=seed,
                         passes=30, alpha='auto', eta='auto', eval_every=None)
        coherence_model = CoherenceModel(model=model, texts=texts, dictionary=dictionary, coherence='c_v')
        cv = coherence_model.get_coherence()
        
        current_topics = []
        words_only = []
        for i in range(8):
            words = [word for word, prob in model.show_topic(i, topn=15)]
            current_topics.append(set(words))
            words_only.append(words)
            
        topic_words_by_seed[seed] = words_only
            
        if seed == 42:
            base_topics = current_topics
            for i in range(8):
                results.append({'seed': seed, 'coherence_cv': cv, 'topic': i, 'matched_topic_base': i, 'jaccard_similarity': 1.0})
        else:
            for i, c_top in enumerate(current_topics):
                best_match = -1
                best_sim = -1
                for j, b_top in enumerate(base_topics):
                    sim = len(c_top.intersection(b_top)) / len(c_top.union(b_top))
                    if sim > best_sim:
                        best_sim = sim
                        best_match = j
                results.append({'seed': seed, 'coherence_cv': cv, 'topic': i, 'matched_topic_base': best_match, 'jaccard_similarity': best_sim})
                
    res_df = pd.DataFrame(results)
    save_dataframe(res_df, '04_lda_seed_stability.csv')
    
    with pd.ExcelWriter(OUTPUT_DIR / '04_lda_topics_by_seed.xlsx') as writer:
        for seed, words_list in topic_words_by_seed.items():
            df = pd.DataFrame(words_list).T
            df.columns = [f"Topic_{i}" for i in range(8)]
            df.to_excel(writer, sheet_name=str(seed), index=False)

def run_full_topic_distribution():
    logging.info("Running Analysis 6: Full Topic Distribution")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    df_topics = load_data('matriz_doc_topic.csv')
    df_unificado = load_data('corpus_unificado.csv')
    
    if df_sent.empty or df_topics.empty or df_unificado.empty:
        return
        
    merged = df_sent.merge(df_topics, on='id', how='inner')
    merged = merged.merge(df_unificado[['id', 'legislatura']], on='id', how='left')
    
    topic_cols = [c for c in df_topics.columns if c.startswith('topic_')]
    
    dist_party = merged.groupby('partido')[topic_cols].mean().reset_index()
    save_dataframe(dist_party, '05_topic_distribution_full.csv')
    
    dist_party_chamber = merged.groupby(['partido', 'legislatura'])[topic_cols].mean().reset_index()
    save_dataframe(dist_party_chamber, '05_topic_distribution_party_chamber.csv')

def run_representative_fragments():
    logging.info("Running Analysis 7: Representative Fragments")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    df_topics = load_data('matriz_doc_topic.csv')
    df_unificado = load_data('corpus_unificado.csv')
    
    if df_sent.empty or df_topics.empty:
        return
        
    merged = df_sent.merge(df_topics, on='id', how='inner')
    merged = merged.merge(df_unificado[['id', 'legislatura']], on='id', how='left')
    
    topic_cols = [c for c in df_topics.columns if c.startswith('topic_')]
    
    reps = []
    for tc in topic_cols:
        top3 = merged.nlargest(3, tc)
        for _, row in top3.iterrows():
            words = str(row.get('texto_limpio', '')).split()
            excerpt = ' '.join(words[:100]) + '...' if len(words) > 100 else ' '.join(words)
            reps.append({
                'topic': tc,
                'probability': row[tc],
                'party': row['partido'],
                'chamber': row.get('legislatura', ''),
                'date': row.get('fecha', ''),
                'speaker': row['orador'],
                'excerpt': excerpt
            })
            
    save_dataframe(pd.DataFrame(reps), '06_representative_topic_documents.xlsx')

def run_intervention_level_data():
    logging.info("Running Analysis 8: IP Components at Intervention Level")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    df_topics = load_data('matriz_doc_topic.csv')
    df_unificado = load_data('corpus_unificado.csv')
    
    if df_sent.empty:
        return
        
    merged = df_sent.copy()
    if not df_topics.empty:
        merged = merged.merge(df_topics, on='id', how='left')
    if not df_unificado.empty:
        merged = merged.merge(df_unificado[['id', 'legislatura']], on='id', how='left')
        
    merged['abs_sentiment'] = merged['sentimiento_score'].abs()
    
    cols_to_keep = {
        'orador': 'speaker_id',
        'orador': 'speaker_name',
        'partido': 'party',
        'legislatura': 'chamber',
        'fecha': 'date',
        'num_palabras': 'word_count',
        'sentimiento_score': 'sentiment',
        'abs_sentiment': 'abs_sentiment',
        'adversarialidad': 'adversariality',
        'heteroglosia': 'heteroglossia',
        'polarizacion_index': 'IP'
    }
    
    renamed = merged.rename(columns=cols_to_keep)
    
    # Ensure all topic columns are present
    for i in range(1, 9):
        tc = f'topic_{i}'
        if tc in merged.columns:
            renamed[tc] = merged[tc]
            
    final_cols = list(set(cols_to_keep.values()) | {f'topic_{i}' for i in range(1, 9) if f'topic_{i}' in merged.columns})
    final_df = renamed[[c for c in final_cols if c in renamed.columns]]
    save_dataframe(final_df, '07_analysis_level_data.csv')

def get_descriptives(series):
    n = len(series.dropna())
    mean = series.mean()
    sd = series.std()
    se = sd / np.sqrt(n) if n > 0 else 0
    return {
        'n': n, 'mean': mean, 'sd': sd,
        'median': series.median(),
        'q1': series.quantile(0.25),
        'q3': series.quantile(0.75),
        'min': series.min(),
        'max': series.max(),
        'se': se,
        'ci95_lower': mean - 1.96 * se,
        'ci95_upper': mean + 1.96 * se
    }

def run_ip_descriptives():
    logging.info("Running Analysis 9: IP Descriptive Statistics")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    if df_sent.empty:
        return
        
    df_sent['abs_sentiment'] = df_sent['sentimiento_score'].abs()
    vars_to_describe = ['abs_sentiment', 'adversarialidad', 'heteroglosia', 'polarizacion_index']
    
    results = []
    for p in ['Democrat', 'Republican', 'Independent']:
        df_p = df_sent[df_sent['partido'] == p]
        if len(df_p) > 0:
            for v in vars_to_describe:
                desc = get_descriptives(df_p[v])
                desc['party'] = p
                desc['variable'] = v
                results.append(desc)
                
    save_dataframe(pd.DataFrame(results), '08_ip_descriptives.csv')

def run_speaker_level_tests():
    logging.info("Running Analysis 10: Speaker-Level Comparison")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    if df_sent.empty:
        return
        
    df_sent['abs_sentiment'] = df_sent['sentimiento_score'].abs()
    speaker_means = df_sent.groupby(['orador', 'partido']).agg(
        n_interventions=('id', 'count'),
        ip_mean=('polarizacion_index', 'mean'),
        abs_sentiment_mean=('abs_sentiment', 'mean'),
        adversariality_mean=('adversarialidad', 'mean'),
        heteroglossia_mean=('heteroglosia', 'mean')
    ).reset_index()
    
    speaker_means.rename(columns={'orador': 'speaker_id', 'partido': 'party'}, inplace=True)
    save_dataframe(speaker_means, '09_speaker_level_means.csv')
    
    dem = speaker_means[speaker_means['party'] == 'Democrat']
    rep = speaker_means[speaker_means['party'] == 'Republican']
    
    tests = []
    for v in ['ip_mean', 'abs_sentiment_mean', 'adversariality_mean', 'heteroglossia_mean']:
        d_vals = dem[v].dropna()
        r_vals = rep[v].dropna()
        
        if len(d_vals) > 0 and len(r_vals) > 0:
            t_stat, p_val = stats.ttest_ind(d_vals, r_vals, equal_var=False)
            u_stat, u_pval = stats.mannwhitneyu(d_vals, r_vals)
            
            n1, n2 = len(d_vals), len(r_vals)
            m1, m2 = d_vals.mean(), r_vals.mean()
            v1, v2 = d_vals.var(ddof=1), r_vals.var(ddof=1)
            
            s_pooled = np.sqrt(((n1-1)*v1 + (n2-1)*v2) / (n1+n2-2))
            correction = 1 - 3/(4*(n1+n2)-9)
            hedges_g = ((m1 - m2) / s_pooled) * correction if s_pooled > 0 else np.nan
            
            tests.append({
                'variable': v,
                'mean_dem': m1, 'mean_rep': m2, 'difference': m1 - m2,
                'welch_t': t_stat, 'welch_p': p_val,
                'mannwhitney_u': u_stat, 'mannwhitney_p': u_pval,
                'hedges_g': hedges_g
            })
            
    save_dataframe(pd.DataFrame(tests), '10_speaker_level_tests.csv')

def run_cluster_bootstrap():
    logging.info("Running Analysis 11: Cluster Bootstrap")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    if df_sent.empty:
        return
        
    dem = df_sent[df_sent['partido'] == 'Democrat'][['orador', 'polarizacion_index']]
    rep = df_sent[df_sent['partido'] == 'Republican'][['orador', 'polarizacion_index']]
    
    dem_speakers = dem['orador'].unique()
    rep_speakers = rep['orador'].unique()
    
    n_boot = 10000
    np.random.seed(42)
    deltas = []
    
    dem_grouped = [group['polarizacion_index'].values for _, group in dem.groupby('orador')]
    rep_grouped = [group['polarizacion_index'].values for _, group in rep.groupby('orador')]
    
    n_dem_speakers = len(dem_grouped)
    n_rep_speakers = len(rep_grouped)
    
    start_time = time.time()
    for i in range(n_boot):
        dem_samp = np.random.choice(n_dem_speakers, n_dem_speakers, replace=True)
        rep_samp = np.random.choice(n_rep_speakers, n_rep_speakers, replace=True)
        
        dem_vals = np.concatenate([dem_grouped[idx] for idx in dem_samp])
        rep_vals = np.concatenate([rep_grouped[idx] for idx in rep_samp])
        
        deltas.append(dem_vals.mean() - rep_vals.mean())
        
        if (i+1) % 2000 == 0:
            logging.info(f"Bootstrap progress: {i+1}/10000 (Time: {time.time()-start_time:.1f}s)")
            
    deltas = np.array(deltas)
    obs_diff = dem['polarizacion_index'].mean() - rep['polarizacion_index'].mean()
    
    res = {
        'observed_difference': obs_diff,
        'bootstrap_mean': deltas.mean(),
        'ci95_lower': np.percentile(deltas, 2.5),
        'ci95_upper': np.percentile(deltas, 97.5),
        'prob_difference_gt_0': (deltas > 0).mean(),
        'n_bootstrap': n_boot
    }
    
    pd.DataFrame({'delta': deltas}).to_csv(OUTPUT_DIR / '11_cluster_bootstrap_distribution.csv', index=False)
    save_dataframe(pd.DataFrame([res]), '11_cluster_bootstrap_ip.csv')

def run_ip_regressions():
    logging.info("Running Analysis 12: Regression Models")
    if not HAS_STATSMODELS:
        logging.error("statsmodels not installed. Skipping regressions.")
        return
        
    df_sent = load_data('sentimiento_por_intervencion.csv')
    df_unificado = load_data('corpus_unificado.csv')
    df_topics = load_data('matriz_doc_topic.csv')
    
    if df_sent.empty: return
    
    df = df_sent.merge(df_unificado[['id', 'legislatura']], on='id', how='left')
    if not df_topics.empty:
        df = df.merge(df_topics[['id', 'tema_dominante']], on='id', how='left')
        
    df = df[df['partido'].isin(['Democrat', 'Republican'])].dropna(subset=['polarizacion_index', 'orador'])
    df['party_dem'] = (df['partido'] == 'Democrat').astype(int)
    
    y = df['polarizacion_index']
    groups = df['orador']
    
    results = []
    
    # Model 1
    X1 = sm.add_constant(df[['party_dem']])
    m1 = sm.OLS(y, X1).fit(cov_type='cluster', cov_kwds={'groups': groups})
    
    # Model 2
    df['chamber_senate'] = (df['legislatura'].str.contains('Senate', case=False, na=False)).astype(int)
    df['month'] = pd.to_datetime(df['fecha']).dt.month.astype(str)
    X2_cols = ['party_dem', 'chamber_senate']
    X2_dummies = pd.get_dummies(df['month'], drop_first=True).astype(float)
    X2 = sm.add_constant(pd.concat([df[X2_cols], X2_dummies], axis=1))
    m2 = sm.OLS(y, X2).fit(cov_type='cluster', cov_kwds={'groups': groups})
    
    # Model 3
    X3 = X2.copy()
    if 'tema_dominante' in df.columns:
        X3_topics = pd.get_dummies(df['tema_dominante'], drop_first=True).astype(float)
        X3 = pd.concat([X3, X3_topics], axis=1)
        m3 = sm.OLS(y, X3).fit(cov_type='cluster', cov_kwds={'groups': groups})
    else:
        m3 = m2
        
    for i, m in enumerate([m1, m2, m3], 1):
        if 'party_dem' in m.params:
            results.append({
                'model': f'Model {i}',
                'coef_party_dem': m.params['party_dem'],
                'cluster_se': m.bse['party_dem'],
                't_stat': m.tvalues['party_dem'],
                'p_value': m.pvalues['party_dem'],
                'ci95_lower': m.conf_int().loc['party_dem', 0],
                'ci95_upper': m.conf_int().loc['party_dem', 1],
                'N': int(m.nobs),
                'n_clusters': len(groups.unique()),
                'R2': m.rsquared
            })
            
    save_dataframe(pd.DataFrame(results), '12_ip_regressions.csv')

def run_monthly_ip():
    logging.info("Running Analysis 13: Monthly IP Evolution")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    if df_sent.empty or 'fecha' not in df_sent.columns:
        return
        
    df_sent['month'] = pd.to_datetime(df_sent['fecha']).dt.to_period('M').astype(str)
    
    res = []
    for p in ['Democrat', 'Republican']:
        grp = df_sent[df_sent['partido'] == p].groupby('month')
        agg = grp.agg(n=('id', 'count'), ip_mean=('polarizacion_index', 'mean'), ip_sd=('polarizacion_index', 'std')).reset_index()
        agg['ci95_lower'] = agg['ip_mean'] - 1.96 * (agg['ip_sd'] / np.sqrt(agg['n']))
        agg['ci95_upper'] = agg['ip_mean'] + 1.96 * (agg['ip_sd'] / np.sqrt(agg['n']))
        agg['party'] = p
        res.append(agg)
        
    df_res = pd.concat(res, ignore_index=True)
    save_dataframe(df_res, '13_monthly_ip.csv')
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(12, 6))
        for p, color in [('Democrat', '#2166ac'), ('Republican', '#b2182b')]:
            d = df_res[df_res['party'] == p].sort_values('month')
            x = np.arange(len(d))
            plt.plot(x, d['ip_mean'], label=p, color=color, marker='o')
            plt.fill_between(x, d['ci95_lower'], d['ci95_upper'], color=color, alpha=0.2)
            plt.xticks(x, d['month'], rotation=45)
            
        plt.title('Monthly Polarization Index by Party')
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'fig_monthly_ip.png')
        plt.close()

def run_ip_by_chamber():
    logging.info("Running Analysis 14: IP by Chamber")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    df_unificado = load_data('corpus_unificado.csv')
    
    if df_sent.empty or df_unificado.empty: return
    
    df = df_sent.merge(df_unificado[['id', 'legislatura']], on='id', how='left')
    df['abs_sentiment'] = df['sentimiento_score'].abs()
    
    df = df[df['partido'].isin(['Democrat', 'Republican'])].dropna(subset=['legislatura'])
    df['chamber_short'] = df['legislatura'].apply(lambda x: 'Senate' if 'Senate' in str(x) else 'House')
    df['group'] = df['chamber_short'] + '-' + df['partido']
    
    agg = df.groupby('group').agg(
        N=('id', 'count'),
        n_speakers=('orador', 'nunique'),
        ip_mean=('polarizacion_index', 'mean'),
        sd=('polarizacion_index', 'std'),
        abs_sentiment_mean=('abs_sentiment', 'mean'),
        adversariality_mean=('adversarialidad', 'mean'),
        heteroglossia_mean=('heteroglosia', 'mean')
    ).reset_index()
    agg['ci95'] = 1.96 * (agg['sd'] / np.sqrt(agg['N']))
    
    save_dataframe(agg, '14_ip_by_chamber.csv')

def run_ip_weight_sensitivity():
    logging.info("Running Analysis 15: IP Weight Sensitivity")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    if df_sent.empty: return
    
    df_sent['S'] = df_sent['sentimiento_score'].abs()
    df_sent['A'] = df_sent['adversarialidad']
    df_sent['H'] = df_sent['heteroglosia']
    
    specs = {
        'Base': (0.40, 0.40, 0.20),
        'Equal': (0.3333, 0.3333, 0.3333),
        'More sentiment': (0.50, 0.30, 0.20),
        'More adversariality': (0.30, 0.50, 0.20),
        'More heteroglossia': (0.35, 0.35, 0.30),
        'Less heteroglossia': (0.45, 0.45, 0.10)
    }
    
    results = []
    base_ip = df_sent['S']*0.4 + df_sent['A']*0.4 + df_sent['H']*0.2
    
    for name, (ws, wa, wh) in specs.items():
        ip_alt = df_sent['S']*ws + df_sent['A']*wa + df_sent['H']*wh
        df_sent['ip_alt'] = ip_alt
        
        corr = base_ip.corr(ip_alt)
        dem_ip = df_sent[df_sent['partido'] == 'Democrat']['ip_alt'].mean()
        rep_ip = df_sent[df_sent['partido'] == 'Republican']['ip_alt'].mean()
        
        results.append({
            'specification': name,
            'w_s': ws, 'w_a': wa, 'w_h': wh,
            'ip_dem': dem_ip, 'ip_rep': rep_ip,
            'difference': dem_ip - rep_ip,
            'correlation_with_base': corr
        })
        
    save_dataframe(pd.DataFrame(results), '15_ip_weight_sensitivity.csv')

def run_ip_scale():
    logging.info("Running Analysis 16: IP Scale")
    df_sent = load_data('sentimiento_por_intervencion.csv')
    if df_sent.empty: return
    
    res = []
    for g, df_g in [('Full corpus', df_sent), 
                    ('Democrat', df_sent[df_sent['partido'] == 'Democrat']),
                    ('Republican', df_sent[df_sent['partido'] == 'Republican'])]:
        if len(df_g) == 0: continue
        s = df_g['polarizacion_index']
        res.append({
            'group': g,
            'p5': s.quantile(0.05), 'p25': s.quantile(0.25),
            'p50_median': s.median(), 'p75': s.quantile(0.75),
            'p95': s.quantile(0.95),
            'min': s.min(), 'max': s.max(), 'mean': s.mean(),
            'theoretical_range_max': 'Depends on normalization max'
        })
    save_dataframe(pd.DataFrame(res), '16_ip_scale.csv')

def run_adversarial_normalized():
    logging.info("Running Analysis 17: Normalized Adversarial Terms")
    df_limpio = load_data('corpus_limpio.csv')
    if df_limpio.empty: return
    
    terms_to_check = ['crisis', 'risk', 'problem', 'attack', 'illegal', 'abuse', 
                      'chaos', 'threat', 'crime', 'devastating', 'fraud', 'radical']
                      
    dem = df_limpio[df_limpio['partido'] == 'Democrat']
    rep = df_limpio[df_limpio['partido'] == 'Republican']
    
    dem_words = dem['num_palabras'].sum()
    rep_words = rep['num_palabras'].sum()
    
    dem_text = ' '.join(dem['texto_limpio'].dropna())
    rep_text = ' '.join(rep['texto_limpio'].dropna())
    
    res = []
    for t in terms_to_check:
        fd = len(re.findall(rf'\b{t}\b', dem_text))
        fr = len(re.findall(rf'\b{t}\b', rep_text))
        res.append({
            'term': t,
            'freq_dem': fd,
            'rate_dem_per_100k': fd / dem_words * 100000 if dem_words else 0,
            'freq_rep': fr,
            'rate_rep_per_100k': fr / rep_words * 100000 if rep_words else 0
        })
    save_dataframe(pd.DataFrame(res), '17_adversarial_terms_normalized.csv')

def run_weighted_log_odds():
    logging.info("Running Analysis 18: Weighted Log-Odds")
    df_tokens = load_data('corpus_tokens.csv')
    if df_tokens.empty: return
    
    dem_tokens = []
    rep_tokens = []
    
    for _, row in df_tokens.iterrows():
        tok_str = str(row.get('tokens', ''))
        tokens = tok_str.split() if tok_str else []
        if row['partido'] == 'Democrat': dem_tokens.extend(tokens)
        elif row['partido'] == 'Republican': rep_tokens.extend(tokens)
        
    from collections import Counter
    cd = Counter(dem_tokens)
    cr = Counter(rep_tokens)
    
    nd = sum(cd.values())
    nr = sum(cr.values())
    
    if nd == 0 or nr == 0:
        logging.warning("  No tokens found for one party. Skipping.")
        return
    
    vocab = set(cd.keys()) | set(cr.keys())
    prior = Counter({w: cd[w] + cr[w] for w in vocab})
    alpha = sum(prior.values())
    
    results = []
    for w in vocab:
        if prior[w] < 50: continue  # Filter low freq
        
        yd = cd[w]
        yr = cr[w]
        
        alpha_w = prior[w]
        
        denom_d = nd + alpha - yd - alpha_w
        denom_r = nr + alpha - yr - alpha_w
        if denom_d <= 0 or denom_r <= 0:
            continue
        
        odds_d = (yd + alpha_w) / denom_d
        odds_r = (yr + alpha_w) / denom_r
        
        if odds_d <= 0 or odds_r <= 0:
            continue
        
        log_odds = np.log(odds_d) - np.log(odds_r)
        
        var = 1/(yd + alpha_w) + 1/denom_d + 1/(yr + alpha_w) + 1/denom_r
        z_score = log_odds / np.sqrt(var) if var > 0 else 0
        
        results.append({
            'term': w, 'freq_dem': yd, 'freq_rep': yr,
            'rate_dem': round(yd/nd*10000, 4) if nd else 0,
            'rate_rep': round(yr/nr*10000, 4) if nr else 0,
            'log_odds': round(log_odds, 4), 'z_score': round(z_score, 4)
        })
        
    if not results:
        logging.warning("  No terms passed filter. Skipping.")
        return
    
    res_df = pd.DataFrame(results)
    top_dem = res_df.nlargest(20, 'z_score')
    top_rep = res_df.nsmallest(20, 'z_score')
    
    final_df = pd.concat([top_dem, top_rep]).sort_values('z_score', ascending=False)
    save_dataframe(final_df, '18_weighted_log_odds.csv')

def run_concordances():
    logging.info("Running Analysis 19: Concordances")
    df_limpio = load_data('corpus_limpio.csv')
    df_unificado = load_data('corpus_unificado.csv')
    if df_limpio.empty: return
    
    df = df_limpio.merge(df_unificado[['id', 'legislatura']], on='id', how='left')
    
    targets = {
        'Democrat': ['crisis', 'chaos', 'devastating'],
        'Republican': ['illegal', 'fraud', 'radical']
    }
    
    np.random.seed(42)
    res = []
    
    for party, terms in targets.items():
        party_df = df[df['partido'] == party].dropna(subset=['texto_limpio'])
        
        for term in terms:
            matches = []
            pattern = re.compile(rf'\b{term}\b', re.IGNORECASE)
            
            for _, row in party_df.iterrows():
                text = row['texto_limpio']
                for m in pattern.finditer(text):
                    start = max(0, m.start() - 250)
                    end = min(len(text), m.end() + 250)
                    
                    context = text[start:end]
                    # Make sure we split on words
                    words = context.split()
                    if len(words) > 80:
                        context = ' '.join(words[len(words)//2 - 40 : len(words)//2 + 40])
                        
                    matches.append({
                        'term': term, 'party': party,
                        'speaker': row['orador'], 'date': row.get('fecha', ''),
                        'chamber': row.get('legislatura', ''),
                        'context': '... ' + context + ' ...'
                    })
                    
            if len(matches) > 20:
                matches = list(np.random.choice(matches, 20, replace=False))
            res.extend(matches)
            
    save_dataframe(pd.DataFrame(res), '19_concordances.xlsx')

def run_concordance_template():
    logging.info("Running Analysis 20: Concordance Coding Template")
    path = OUTPUT_DIR / '19_concordances.xlsx'
    if not path.exists():
        path = OUTPUT_DIR / '19_concordances.csv'
        
    if not path.exists(): return
    
    df = pd.read_excel(path) if path.suffix == '.xlsx' else pd.read_csv(path)
    df['manual_context_class'] = ""
    df['target'] = ""
    
    save_dataframe(df, '20_concordance_coding_template.xlsx')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--section', nargs='+', default=['all'])
    args = parser.parse_args()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    sections = args.section
    if 'all' in sections:
        sections = [str(i) for i in range(1, 21)]
        
    funcs = {
        '1': run_corpus_diagnostics,
        '2': run_threshold_sensitivity,
        '3': run_lda_specification,
        '4': run_k_selection,
        '5': run_seed_stability,
        '6': run_full_topic_distribution,
        '7': run_representative_fragments,
        '8': run_intervention_level_data,
        '9': run_ip_descriptives,
        '10': run_speaker_level_tests,
        '11': run_cluster_bootstrap,
        '12': run_ip_regressions,
        '13': run_monthly_ip,
        '14': run_ip_by_chamber,
        '15': run_ip_weight_sensitivity,
        '16': run_ip_scale,
        '17': run_adversarial_normalized,
        '18': run_weighted_log_odds,
        '19': run_concordances,
        '20': run_concordance_template
    }
    
    for s in sections:
        if str(s) in funcs:
            funcs[str(s)]()
        else:
            logging.warning(f"Section {s} not found.")

if __name__ == '__main__':
    main()
