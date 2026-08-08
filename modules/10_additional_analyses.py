import pandas as pd
import numpy as np
import scipy.stats as stats
import argparse
import logging
import os
from collections import Counter
import re

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def analysis_1(data_dir, results_dir):
    logging.info("Starting Analysis 1: Standardized IP")
    df = pd.read_csv(os.path.join(data_dir, 'results', 'robustness', '07_analysis_level_data.csv'))
    df = df[df['party'].isin(['Democrat', 'Republican'])].copy()
    
    # Standardize
    df['zS'] = (df['abs_sentiment'] - df['abs_sentiment'].mean()) / df['abs_sentiment'].std()
    df['zA'] = (df['adversariality'] - df['adversariality'].mean()) / df['adversariality'].std()
    df['zH'] = (df['heteroglossia'] - df['heteroglossia'].mean()) / df['heteroglossia'].std()
    
    df['IP_z'] = 0.40 * df['zS'] + 0.40 * df['zA'] + 0.20 * df['zH']
    
    # Party level
    party_means = df.groupby('party')['IP_z'].mean()
    logging.info(f"Party Means (Intervention level):\n{party_means}")
    
    # Legislator level
    leg_df = df.groupby(['speaker_name', 'party'])['IP_z'].mean().reset_index()
    dem_leg = leg_df[leg_df['party'] == 'Democrat']['IP_z'].values
    rep_leg = leg_df[leg_df['party'] == 'Republican']['IP_z'].values
    
    t_stat, p_val_t = stats.ttest_ind(dem_leg, rep_leg, equal_var=False)
    u_stat, p_val_u = stats.mannwhitneyu(dem_leg, rep_leg, alternative='two-sided')
    
    # Hedges' g
    n1, n2 = len(dem_leg), len(rep_leg)
    s1, s2 = np.var(dem_leg, ddof=1), np.var(rep_leg, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    g = (np.mean(dem_leg) - np.mean(rep_leg)) / s_pooled
    g *= (1 - 3 / (4 * (n1 + n2) - 9))
    
    # Bootstrap
    np.random.seed(42)
    n_boot = 10000
    boot_diffs = []
    for _ in range(n_boot):
        b_dem = np.random.choice(dem_leg, size=n1, replace=True)
        b_rep = np.random.choice(rep_leg, size=n2, replace=True)
        boot_diffs.append(np.mean(b_dem) - np.mean(b_rep))
    
    boot_diffs = np.array(boot_diffs)
    ci95 = np.percentile(boot_diffs, [2.5, 97.5])
    p_gt_0 = np.mean(boot_diffs > 0)
    
    results = pd.DataFrame([{
        'welch_t': t_stat, 'welch_p': p_val_t,
        'mannwhitney_u': u_stat, 'mannwhitney_p': p_val_u,
        'hedges_g': g,
        'observed_delta': np.mean(dem_leg) - np.mean(rep_leg),
        'bootstrap_mean': np.mean(boot_diffs),
        'ci95_lower': ci95[0], 'ci95_upper': ci95[1],
        'p_delta_gt_0': p_gt_0
    }])
    results.to_csv(os.path.join(results_dir, '30_standardized_ip_sensitivity.csv'), index=False)
    logging.info("Saved 30_standardized_ip_sensitivity.csv")

def analysis_2(data_dir, results_dir):
    logging.info("Starting Analysis 2: Monthly IP completeness check")
    df = pd.read_csv(os.path.join(data_dir, 'processed', 'corpus_limpio.csv'))
    df['fecha'] = pd.to_datetime(df['fecha'], errors='coerce')
    df['month'] = df['fecha'].dt.to_period('M').astype(str)
    
    counts = df.groupby(['month', 'partido']).size().reset_index(name='n')
    
    for m in ['04', '06', '07', '08']:
        if not counts['month'].str.endswith(f"-{m}").any():
            logging.info(f"Month ending in -{m} has 0 observations.")
            
    counts.to_csv(os.path.join(results_dir, '32_monthly_ip_complete.csv'), index=False)
    logging.info("Saved 32_monthly_ip_complete.csv")

def analysis_3(data_dir, results_dir):
    logging.info("Starting Analysis 3: Weighted log-odds WITHOUT technical vocabulary")
    df = pd.read_csv(os.path.join(data_dir, 'processed', 'corpus_tokens.csv'))
    df = df[df['partido'].isin(['Democrat', 'Republican'])].copy()
    df = df.dropna(subset=['tokens'])
    
    stopwords = {'section', 'sec', 'subsection', 'title', 'paragraph', 'inserting', 'guard', 'defense', 
                 'secretary', 'report', 'fiscal', 'code', 'date', 'amended', 'striking', 'coast', 
                 'committees', 'following', 'program', 'committee', 'page', 'volume', 'number', 
                 'office', 'online', 'publishing', 'issue', 'congressional', 'record', 'government'}
                 
    dem_counts = Counter()
    rep_counts = Counter()
    
    for _, row in df.iterrows():
        party = row['partido']
        tokens = [t for t in str(row['tokens']).split() if t not in stopwords]
        if party == 'Democrat':
            dem_counts.update(tokens)
        else:
            rep_counts.update(tokens)
            
    vocab = set(dem_counts.keys()).union(set(rep_counts.keys()))
    
    data = []
    n_dem = sum(dem_counts.values())
    n_rep = sum(rep_counts.values())
    
    for w in vocab:
        y = dem_counts[w]
        x = rep_counts[w]
        alpha = y + x
        if alpha < 50:
            continue
            
        alpha_0 = n_dem + n_rep
        
        odds_dem = (y + alpha) / (n_dem + alpha_0 - y - alpha)
        odds_rep = (x + alpha) / (n_rep + alpha_0 - x - alpha)
        
        log_odds = np.log(odds_dem) - np.log(odds_rep)
        var = 1/(y + alpha) + 1/(x + alpha)
        z = log_odds / np.sqrt(var)
        
        data.append({'term': w, 'dem_count': y, 'rep_count': x, 'total_count': alpha, 'log_odds': log_odds, 'z_score': z})
        
    res_df = pd.DataFrame(data)
    res_df = res_df.sort_values('z_score', ascending=False)
    
    top_dem = res_df.head(20).copy()
    top_dem['party_assoc'] = 'Democrat'
    top_rep = res_df.tail(20).copy()
    top_rep['party_assoc'] = 'Republican'
    
    final_res = pd.concat([top_dem, top_rep])
    final_res.to_csv(os.path.join(results_dir, '35_weighted_log_odds_substantive.csv'), index=False)
    logging.info("Saved 35_weighted_log_odds_substantive.csv")

def analysis_4(data_dir, results_dir):
    logging.info("Starting Analysis 4: Table 5 frequency reconciliation")
    df = pd.read_csv(os.path.join(data_dir, 'processed', 'corpus_tokens.csv'))
    df = df[df['partido'].isin(['Democrat', 'Republican'])].copy()
    df = df.dropna(subset=['tokens'])
    
    target_terms = ['crisis', 'risk', 'problem', 'attack', 'illegal', 'abuse', 'chaos', 'threat', 'crime', 'devastating', 'fraud', 'radical']
    
    results = []
    
    for party in ['Democrat', 'Republican']:
        party_df = df[df['partido'] == party]
        total_words = 0
        term_intervention_count = {t: 0 for t in target_terms}
        term_total_count = {t: 0 for t in target_terms}
        
        for _, row in party_df.iterrows():
            tokens = str(row['tokens']).split()
            total_words += len(tokens)
            token_counts = Counter(tokens)
            
            for t in target_terms:
                if token_counts[t] > 0:
                    term_intervention_count[t] += 1
                    term_total_count[t] += token_counts[t]
                    
        for t in target_terms:
            results.append({
                'term': t,
                'party': party,
                'n_interventions_containing': term_intervention_count[t],
                'total_occurrences': term_total_count[t],
                'rate_per_100k_words': (term_total_count[t] / total_words) * 100000 if total_words > 0 else 0,
                'total_words': total_words
            })
            
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(results_dir, '34_table5_frequency_definition.csv'), index=False)
    logging.info("Saved 34_table5_frequency_definition.csv")

def main():
    parser = argparse.ArgumentParser(description='Additional Robustness Analyses')
    parser.add_argument('--section', type=str, choices=['1', '2', '3', '4', 'all'], default='all')
    args = parser.parse_args()
    
    data_dir = r"C:\Users\ana_j\OneDrive\ARTÍCULOS\ARTICULO UNIVERSITAS\corpus_politico\data"
    results_dir = os.path.join(data_dir, 'results', 'robustness')
    
    if args.section in ['1', 'all']:
        analysis_1(data_dir, results_dir)
    if args.section in ['2', 'all']:
        analysis_2(data_dir, results_dir)
    if args.section in ['3', 'all']:
        analysis_3(data_dir, results_dir)
    if args.section in ['4', 'all']:
        analysis_4(data_dir, results_dir)

if __name__ == '__main__':
    main()
