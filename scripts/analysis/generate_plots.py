import pandas as pd
import numpy as np
import scipy.stats as stats
# -*- coding: utf-8 -*-import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Rutas
CLEAN_DATA_PATH = '../../data/curated/master_posner_dataset.csv'
MASTER_DATA_PATH = '../00.data/01.curated/master_posner_dataset.csv'
OUT_DIR = 'plots_results'
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Cargar datos
df_clean = pd.read_csv(CLEAN_DATA_PATH)
df_master = pd.read_csv(MASTER_DATA_PATH)

# Obtener puntuaciones de ansiedad y evitación por sujeto
df_scores = df_master[['participant_clean', 'punt_ansiedad', 'punt_evitacion']].drop_duplicates().rename(columns={'participant_clean': 'subject_id'})
# Asegurar mayúsculas para que cruce bien (por si acaso)
df_scores['subject_id'] = df_scores['subject_id'].str.upper()
df_clean['subject_id'] = df_clean['subject_id'].str.upper()

# 2. Filtrar ensayos válidos (sin overt violation)
df_valid = df_clean[df_clean['overt_violation'] == False].copy()

# Filtrado estricto por RT
df_valid = df_valid[
    (df_valid['saccadic_rt_ms'] > 80) & 
    (df_valid['manual_rt_ms'] > 150) & 
    (df_valid['manual_rt_ms'] < 1500)
]

# Merge con scores
df_valid = df_valid.merge(df_scores, on='subject_id', how='inner')

# Estilo de seaborn
sns.set_theme(style="whitegrid", palette="muted")

# ==========================================
# PLOTS 1 & 2: Distribuciones Globales de RT
# ==========================================
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df_valid['saccadic_rt_ms'], bins=50, kde=True, color='dodgerblue')
plt.title('Distribución Global Saccadic RT (ms)')
plt.xlabel('Saccadic RT (ms)')

plt.subplot(1, 2, 2)
sns.histplot(df_valid['manual_rt_ms'], bins=50, kde=True, color='coral')
plt.title('Distribución Global Manual RT (ms)')
plt.xlabel('Manual RT (ms)')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/global_rts_distribution.png', dpi=300)
plt.close()

# ==========================================
# PLOT 3: Correlación RT ocular vs RT manual
# ==========================================
# Calcular promedios por sujeto
df_subj = df_valid.groupby('subject_id').agg({
    'saccadic_rt_ms': 'mean',
    'manual_rt_ms': 'mean',
    'pupil_delta': 'mean',
    'punt_ansiedad': 'first',
    'punt_evitacion': 'first'
}).reset_index()

plt.figure(figsize=(6, 5))
sns.regplot(data=df_subj, x='saccadic_rt_ms', y='manual_rt_ms', color='purple', scatter_kws={'s': 50})
plt.title('Correlación Saccadic RT vs Manual RT (por sujeto)')
plt.xlabel('Mean Saccadic RT (ms)')
plt.ylabel('Mean Manual RT (ms)')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/rt_ocular_vs_manual.png', dpi=300)
plt.close()

# ==========================================
# PLOT 4: RT vs Ansiedad y Evitación
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Manual RT vs Ansiedad
sns.regplot(data=df_subj, x='punt_ansiedad', y='manual_rt_ms', ax=axes[0, 0], color='coral')
axes[0, 0].set_title('Manual RT vs Ansiedad')

# Manual RT vs Evitación
sns.regplot(data=df_subj, x='punt_evitacion', y='manual_rt_ms', ax=axes[0, 1], color='coral')
axes[0, 1].set_title('Manual RT vs Evitación')

# Saccadic RT vs Ansiedad
sns.regplot(data=df_subj, x='punt_ansiedad', y='saccadic_rt_ms', ax=axes[1, 0], color='dodgerblue')
axes[1, 0].set_title('Saccadic RT vs Ansiedad')

# Saccadic RT vs Evitación
sns.regplot(data=df_subj, x='punt_evitacion', y='saccadic_rt_ms', ax=axes[1, 1], color='dodgerblue')
axes[1, 1].set_title('Saccadic RT vs Evitación')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/rts_vs_questionnaires.png', dpi=300)
plt.close()

# ==========================================
# PLOT 5: Pupil Delta vs Ansiedad y Evitación
# ==========================================
# Limpiar nan pupil delta
df_subj_pupil = df_subj.dropna(subset=['pupil_delta'])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Pupil Delta vs Ansiedad
sns.regplot(data=df_subj_pupil, x='punt_ansiedad', y='pupil_delta', ax=axes[0], color='forestgreen')
axes[0].set_title('Pupil Delta vs Ansiedad')

# Pupil Delta vs Evitación
sns.regplot(data=df_subj_pupil, x='punt_evitacion', y='pupil_delta', ax=axes[1], color='forestgreen')
axes[1].set_title('Pupil Delta vs Evitación')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/pupil_vs_questionnaires.png', dpi=300)
plt.close()

print("Plots generated successfully in", OUT_DIR)
