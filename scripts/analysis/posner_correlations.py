import pandas as pd
import numpy as np
import scipy.stats as stats
# -*- coding: utf-8 -*-import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.stats import spearmanr, pearsonr

# Paths
MASTER_DATA_PATH = '../../data/curated/master_posner_dataset.csv'
PARAMS_DATA_PATH = '../00.data/03.results/posner_estimated_parameters.csv'
OUT_DIR = '../00.data/03.results/plots'
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading data...")
# 1. Load Data
df_master = pd.read_csv(MASTER_DATA_PATH)
df_params = pd.read_csv(PARAMS_DATA_PATH)

# Ensure subject ID formatting matches
df_master['participant_clean'] = df_master['participant_clean'].astype(str).str.upper()
df_params['subject_id'] = df_params['subject_id'].astype(str).str.upper()

# 2. Aggregate Master Data (Get RTs and Questionnaire Scores)
# We calculate the mean RT for each subject, and take the first value of their scores.
# Convert RTs to numeric just in case
df_master['rt'] = pd.to_numeric(df_master['rt'], errors='coerce')
df_master['eye_rt_to_targetAOI'] = pd.to_numeric(df_master['eye_rt_to_targetAOI'], errors='coerce')

df_behav = df_master.groupby('participant_clean').agg({
    'rt': 'mean',
    'eye_rt_to_targetAOI': 'mean',
    'punt_ansiedad': 'first',
    'punt_evitacion': 'first'
}).reset_index()

# Rename columns for clarity
df_behav = df_behav.rename(columns={
    'participant_clean': 'subject_id',
    'rt': 'manual_rt_s',
    'eye_rt_to_targetAOI': 'saccadic_rt_ms'
})

# 3. Merge Datasets
df_merged = pd.merge(df_params, df_behav, on='subject_id', how='inner')

# Drop subjects that failed estimation (NaN in FreeEnergy)
df_merged = df_merged.dropna(subset=['FreeEnergy'])

print(f"Merged dataset contains {len(df_merged)} valid subjects.")

# Set visual style
sns.set_theme(style="whitegrid", palette="muted")

# Function to add correlation text to plots
def plot_corr(x, y, ax, **kwargs):
    # Drop NaNs for the pair
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_clean = x[mask]
    y_clean = y[mask]
    
    if len(x_clean) > 2:
        # We use Spearman because parameters can have extreme outlier values when F is very low
        r, p = spearmanr(x_clean, y_clean)
        # Also get Pearson for reference
        rp, pp = pearsonr(x_clean, y_clean)
        ax.annotate(f"Spearman r: {r:.2f} (p={p:.3f})\nPearson r: {rp:.2f} (p={pp:.3f})", 
                    xy=(0.05, 0.95), xycoords='axes fraction', 
                    va='top', ha='left', fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

# ==========================================
# PLOT 1: Tau vs Empirical RTs
# ==========================================
print("Plotting Tau vs RTs...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Tau vs Manual RT
sns.regplot(data=df_merged, x='tau', y='manual_rt_s', ax=axes[0], color='purple', scatter_kws={'alpha': 0.7})
axes[0].set_title('Estimated Tau vs Empirical Manual RT')
axes[0].set_xlabel('Tau (Time Constant for Belief Updating)')
axes[0].set_ylabel('Mean Manual RT (seconds)')
plot_corr(df_merged['tau'], df_merged['manual_rt_s'], axes[0])

# Tau vs Saccadic RT
sns.regplot(data=df_merged, x='tau', y='saccadic_rt_ms', ax=axes[1], color='teal', scatter_kws={'alpha': 0.7})
axes[1].set_title('Estimated Tau vs Empirical Saccadic RT')
axes[1].set_xlabel('Tau (Time Constant for Belief Updating)')
axes[1].set_ylabel('Mean Saccadic RT (ms)')
plot_corr(df_merged['tau'], df_merged['saccadic_rt_ms'], axes[1])

plt.tight_layout()
tau_plot_path = os.path.join(OUT_DIR, 'posner_tau_vs_rt.png')
plt.savefig(tau_plot_path, dpi=300)
plt.close()

# ==========================================
# PLOT 2: Computational Parameters vs Questionnaires
# ==========================================
print("Plotting Parameters vs Questionnaires...")
params = ['psi', 'cue_val', 'beta', 'alpha', 'tau']
questionnaires = ['punt_ansiedad', 'punt_evitacion']

fig, axes = plt.subplots(len(questionnaires), len(params), figsize=(20, 8))

for i, quest in enumerate(questionnaires):
    for j, param in enumerate(params):
        ax = axes[i, j]
        
        # Color based on whether the estimation was good (F > -1500) or bad
        # We'll just plot everything with a single color for clarity, but use robust regression if we wanted
        sns.regplot(data=df_merged, x=param, y=quest, ax=ax, 
                    scatter_kws={'alpha':0.6, 's':50}, 
                    line_kws={'color':'red', 'linewidth':2})
        
        ax.set_title(f'{param} vs {quest}')
        ax.set_xlabel(f'Parameter: {param}')
        ax.set_ylabel(f'Score: {quest}')
        
        plot_corr(df_merged[param], df_merged[quest], ax)

plt.tight_layout()
params_plot_path = os.path.join(OUT_DIR, 'posner_params_vs_questionnaires.png')
plt.savefig(params_plot_path, dpi=300)
plt.close()

print(f"All plots successfully saved in {OUT_DIR}")
