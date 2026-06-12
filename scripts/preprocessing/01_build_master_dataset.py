import pandas as pd
import os
import glob
import numpy as np

# Paths
BASE_DIR = '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner'
CURATED_EXCEL = os.path.join(BASE_DIR, '00.data/01.curated/RESULTADOS  copia.xlsx')
RAW_CLEAN_DIR = os.path.join(BASE_DIR, '00.data/00.raw/clean_subjects')
OUTPUT_CSV = os.path.join(BASE_DIR, '00.data/01.curated/master_posner_dataset.csv')

def main():
    print("=== PIPELINE DE LIMPIEZA POSNER (FASE 2) ===")
    
    # Read curated data
    try:
        df_curated = pd.read_excel(CURATED_EXCEL)
    except Exception as e:
        print(f"Error reading curated excel: {e}")
        return
        
    # Clean participant ID (alphanumeric uppercase)
    df_curated['participant_clean'] = df_curated['participant'].astype(str).str.replace(r'[^A-Za-z0-9]', '', regex=True).str.upper()
    df_curated['participant_clean'] = df_curated['participant_clean'].str.replace('CSV', '')
    
    # FIX: La alumna añadió una 'D' al final de muchos sujetos (ej. NICOLASD en vez de NICOLAS)
    # Vamos a quitar esa 'D' final si existe para forzar el match
    def clean_trailing_d(x):
        if x.endswith('D') and len(x) > 3: # Solo si es un ID largo
            return x[:-1]
        return x
    
    df_curated['participant_clean'] = df_curated['participant_clean'].apply(clean_trailing_d)
    
    clinical_cols = ['participant_clean', 'punt_ansiedad', 'punt_evitacion', 'tipo_apego']
    df_clinical = df_curated[clinical_cols].drop_duplicates(subset=['participant_clean'])
    
    # Scan RAW files in the new organized directory
    raw_csvs = glob.glob(os.path.join(RAW_CLEAN_DIR, '**', '*_results.csv'), recursive=True)
    
    all_trials = []
    for csv_file in raw_csvs:
        if 'gaze_samples' in csv_file or 'markers' in csv_file:
            continue
            
        try:
            df_raw = pd.read_csv(csv_file)
        except Exception:
            continue
            
        # The folder name is the clean ID!
        folder_name = os.path.basename(os.path.dirname(csv_file))
        df_raw['participant_clean'] = folder_name
        
        # Filters
        if 'phase' in df_raw.columns:
            df_raw = df_raw[df_raw['phase'] != 'practice']
        if 'correct' in df_raw.columns:
            df_raw = df_raw[df_raw['correct'].astype(str).str.lower() == 'true']
            
        all_trials.append(df_raw)
        
    if not all_trials:
        print("Error: No data extracted.")
        return
        
    df_all_raw = pd.concat(all_trials, ignore_index=True)
    
    target_cols = [
        'participant_clean', 'trial_in_block', 'cue', 'tloc', 'resp', 
        'rt', 'correct', 'validez', 'alert', 'ior', 
        'eye_rt_to_targetAOI', 'pupil_delta_mean', 'pupil_baseline_mean'
    ]
    available_cols = [c for c in target_cols if c in df_all_raw.columns]
    df_raw_clean = df_all_raw[available_cols]
    
    # Merge
    df_master = pd.merge(df_raw_clean, df_clinical, on='participant_clean', how='inner')
    
    n_subj_raw = df_all_raw['participant_clean'].nunique()
    n_subj_merged = df_master['participant_clean'].nunique()
    
    print(f"\n--- REPORTE FINAL DE SUJETOS ---")
    print(f"Sujetos en Excel Curado: {len(df_clinical)}")
    print(f"Sujetos extraídos de RAW: {n_subj_raw}")
    print(f"SUJETOS FINALES EMPAREJADOS (MERGE): {n_subj_merged}")
    
    if n_subj_merged > 0:
        print(f"IDs que han hecho match: {df_master['participant_clean'].unique().tolist()}")
        df_master.to_csv(OUTPUT_CSV, index=False)
        print(f"\nBase guardada lista para Saccade Extractor.")

if __name__ == '__main__':
    main()
