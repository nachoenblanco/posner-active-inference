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

# Filtrar solo ensayos válidos de Window 1 (Covert maintained en el delay)
df_valid = df_clean[df_clean['overt_violation_w1'] == False].copy()

# Obtener métricas conductuales y cuestionarios por ensayo del df_master
# El df_master debería tener rt y aciertos, pero la correspondencia exacta ensayo a ensayo
# puede ser tricky si no hay id de ensayo.
# Por simplicidad, calculamos la media por sujeto en MASTER para RT conductual y scores
df_master_subj = df_master.groupby('participant_clean').agg({
    'rt': 'mean',
    'punt_ansiedad': 'first',
    'punt_evitacion': 'first'
}).reset_index().rename(columns={'participant_clean': 'subject_id'})

df_master_subj['subject_id'] = df_master_subj['subject_id'].str.upper()
df_valid['subject_id'] = df_valid['subject_id'].str.upper()

# Calcular métricas oculométricas por sujeto
df_ocular_subj = df_valid.groupby('subject_id').agg({
    'overt_break_w2': 'mean', # Rate de foveación al target
    'microsaccade_count': 'mean', # Tasa media de microsacádicos (solo en ensayos covert)
    'pupil_delta': 'mean'
}).reset_index()

# Cruzar todo
df_subj = df_ocular_subj.merge(df_master_subj, on='subject_id', how='inner')

sns.set_theme(style="whitegrid", palette="muted")

# ==========================================
# PLOT 1: Overt Break Rate vs Cuestionarios
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.regplot(data=df_subj, x='punt_ansiedad', y='overt_break_w2', ax=axes[0], color='crimson')
axes[0].set_title('Tasa de Foveación (Overt Break) vs Ansiedad')
axes[0].set_ylabel('Proporción de Overt Breaks')

sns.regplot(data=df_subj, x='punt_evitacion', y='overt_break_w2', ax=axes[1], color='crimson')
axes[1].set_title('Tasa de Foveación (Overt Break) vs Evitación')
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/overt_break_vs_questionnaires.png', dpi=300)
plt.close()

# ==========================================
# PLOT 2: Microsaccade Rate vs Cuestionarios
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.regplot(data=df_subj, x='punt_ansiedad', y='microsaccade_count', ax=axes[0], color='darkorange')
axes[0].set_title('Tasa de Microsacádicos vs Ansiedad')
axes[0].set_ylabel('Microsacádicos por ensayo')

sns.regplot(data=df_subj, x='punt_evitacion', y='microsaccade_count', ax=axes[1], color='darkorange')
axes[1].set_title('Tasa de Microsacádicos vs Evitación')
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/microsaccades_vs_questionnaires.png', dpi=300)
plt.close()

# ==========================================
# PLOT 3: Manual RT & Pupil vs Cuestionarios
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

sns.regplot(data=df_subj, x='punt_ansiedad', y='rt', ax=axes[0, 0], color='dodgerblue')
axes[0, 0].set_title('RT Conductual vs Ansiedad')

sns.regplot(data=df_subj, x='punt_evitacion', y='rt', ax=axes[0, 1], color='dodgerblue')
axes[0, 1].set_title('RT Conductual vs Evitación')

sns.regplot(data=df_subj, x='punt_ansiedad', y='pupil_delta', ax=axes[1, 0], color='forestgreen')
axes[1, 0].set_title('Pupila (Delta) vs Ansiedad')

sns.regplot(data=df_subj, x='punt_evitacion', y='pupil_delta', ax=axes[1, 1], color='forestgreen')
axes[1, 1].set_title('Pupila (Delta) vs Evitación')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/behavior_pupil_vs_questionnaires.png', dpi=300)
plt.close()

print("Plots generated successfully in", OUT_DIR)
