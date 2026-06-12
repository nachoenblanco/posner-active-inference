import pandas as pd
import numpy as np
from scipy import stats

base_dir = '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/'
df = pd.read_csv(f'{base_dir}01.preprocessed/posner_clean_dataset.csv')
params = pd.read_csv(f'{base_dir}03.results/Ridge_reg/posner_covert_parameters.csv')

df = df.dropna(subset=['manual_rt_ms'])
df = df[(df['overt_violation_w1'] == False) & (df['overt_break_w2'] == False) & (df['correct'] == True)]

for _, row in params.dropna(subset=['est_cue_val']).iterrows():
    subj = str(row['subject_id']).strip()
    if subj == 'nan' or subj == '': continue
    
    subj_data = df[df['subject_id'] == subj]
    
    valid_idx = subj_data['cue'] == subj_data['tloc']
    invalid_idx = (subj_data['cue'] != 'N') & (subj_data['cue'] != subj_data['tloc'])
    
    rt_valid = subj_data.loc[valid_idx, 'manual_rt_ms'].values
    rt_invalid = subj_data.loc[invalid_idx, 'manual_rt_ms'].values
    
    if len(rt_valid) == 0 or len(rt_invalid) == 0: continue
    
    t_stat, p_val = stats.ttest_ind(rt_invalid, rt_valid)
    posner_effect = rt_invalid.mean() - rt_valid.mean()
    
    print(f"Subj {subj}: cue_val = {row['est_cue_val']:.4f} | Effect = {posner_effect:5.1f} ms | p = {p_val:.3f}")
