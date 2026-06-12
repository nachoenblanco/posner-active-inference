import os
import glob
import pandas as pd
import numpy as np
import json
from scipy.signal import butter, filtfilt

# --- Configuración del Entorno de Pantalla ---
SCREEN_WIDTH_PX = 1920
SCREEN_HEIGHT_PX = 1080
SCREEN_WIDTH_CM = 53.0
SCREEN_HEIGHT_CM = 30.0

def load_calibration_distance(calibration_file, retries=3, delay=2):
    if not calibration_file:
        return 60.0
    for i in range(retries):
        try:
            with open(calibration_file[0], 'r') as f:
                calib = json.load(f)
            return calib.get('viewing_distance', {}).get('mean_cm', 60.0)
        except Exception as e:
            if i == retries - 1:
                print(f"Error leyendo {calibration_file[0]}: {e}. Usando 60.0 por defecto.")
                return 60.0
            print(f"    Intento {i+1} fallido para {os.path.basename(calibration_file[0])} ({e}). Reintentando...")
            import time
            time.sleep(delay)

def preprocess_pupil(df, padding_ms=50, sampling_rate=120):
    pad_samples = int((padding_ms / 1000.0) * sampling_rate)
    df['pupil_raw'] = np.where(
        (df['left_pupil_validity'] == 1) & (df['right_pupil_validity'] == 1),
        (df['left_pupil_diameter'] + df['right_pupil_diameter']) / 2,
        np.nan
    )
    df['pupil_raw'] = df['pupil_raw'].bfill().ffill() # Fallback simple si ambos fallan todo el rato no pasa, pero por si acaso.
    invalid_mask = df['pupil_raw'].isna()
    padded_mask = invalid_mask.rolling(window=pad_samples*2 + 1, center=True, min_periods=1).max().astype(bool)
    df['pupil_padded'] = df['pupil_raw']
    df.loc[padded_mask, 'pupil_padded'] = np.nan
    
    # Spline
    df['pupil_interp'] = df['pupil_padded'].interpolate(method='spline', order=3, limit_direction='both')
    
    # Butterworth 4Hz
    nyq = 0.5 * sampling_rate
    b, a = butter(4, 4.0 / nyq, btype='low', analog=False)
    temp_signal = df['pupil_interp'].bfill().ffill()
    df['pupil_filtered'] = filtfilt(b, a, temp_signal)
    return df

def extract_saccades(df, dist_mean_cm):
    distance_col = np.full(len(df), dist_mean_cm)
    
    def parse_point(col):
        cleaned = col.astype(str).str.replace('(', '', regex=False).str.replace(')', '', regex=False)
        split = cleaned.str.split(',', expand=True)
        return pd.to_numeric(split[0], errors='coerce'), pd.to_numeric(split[1], errors='coerce')

    df['x_norm'], df['y_norm'] = parse_point(df['left_gaze_point_on_display_area'])
    xr, yr = parse_point(df['right_gaze_point_on_display_area'])
    df['x_norm'] = df['x_norm'].fillna(xr)
    df['y_norm'] = df['y_norm'].fillna(yr)
    
    df['x_pix'] = df['x_norm'] * SCREEN_WIDTH_PX
    df['y_pix'] = df['y_norm'] * SCREEN_HEIGHT_PX
    df['x_pix'] = df['x_pix'].rolling(3, center=True, min_periods=1).median()
    df['y_pix'] = df['y_pix'].rolling(3, center=True, min_periods=1).median()
    
    x_center_pix = df['x_pix'].to_numpy() - (SCREEN_WIDTH_PX / 2)
    y_center_pix = df['y_pix'].to_numpy() - (SCREEN_HEIGHT_PX / 2)
    
    x_cm = x_center_pix * (SCREEN_WIDTH_CM / SCREEN_WIDTH_PX)
    y_cm = y_center_pix * (SCREEN_HEIGHT_CM / SCREEN_HEIGHT_PX)
    
    # Vector de grados desde el centro
    df['deg_x'] = np.degrees(np.arctan2(x_cm, distance_col))
    df['deg_y'] = np.degrees(np.arctan2(y_cm, distance_col))
    df['dist_from_center_deg'] = np.sqrt(df['deg_x']**2 + df['deg_y']**2)
    
    dt = 1.0 / 120.0
    vx = np.diff(df['deg_x'], prepend=df['deg_x'].iloc[0]) / dt
    vy = np.diff(df['deg_y'], prepend=df['deg_y'].iloc[0]) / dt
    
    df['velocity_deg_s'] = np.sqrt(vx**2 + vy**2)
    df['is_saccade'] = df['velocity_deg_s'] > 30.0
    
    return df

import time

def read_csv_with_retry(filepath, retries=3, delay=2):
    print(f"      Leyendo {os.path.basename(filepath)}...")
    for i in range(retries):
        try:
            return pd.read_csv(filepath)
        except Exception as e:
            if i == retries - 1:
                raise e
            print(f"        Intento {i+1} fallido para {os.path.basename(filepath)} ({e}). Reintentando...")
            time.sleep(delay)

def build_dataset(raw_dir, output_file):
    subject_dirs = glob.glob(os.path.join(raw_dir, '*'))
    all_trials = []
    
    for sdir in sorted(subject_dirs):
        if not os.path.isdir(sdir): continue
        subject_id = os.path.basename(sdir)
        
        print(f"Procesando {subject_id}...")
        
        gaze_files = glob.glob(os.path.join(sdir, f'*_results_gaze_samples.csv'))
        trial_files = glob.glob(os.path.join(sdir, f'*_results.csv'))
        marker_files = glob.glob(os.path.join(sdir, f'*_results_markers.csv'))
        calib_files = glob.glob(os.path.join(sdir, f'calibration_*.json'))
        
        if not gaze_files or not trial_files or not marker_files:
            print(f"  Faltan archivos para {subject_id}, saltando...")
            continue
            
        try:
            df_gaze = read_csv_with_retry(gaze_files[0])
            df_trials = read_csv_with_retry(trial_files[0])
            df_markers = read_csv_with_retry(marker_files[0])
        except Exception as e:
            print(f"  Error fatal leyendo archivos para {subject_id}: {e}. Saltando...")
            continue
        
        # 1. Preprocesar las señales crudas enteras del sujeto
        dist_cm = load_calibration_distance(calib_files)
        df_gaze = preprocess_pupil(df_gaze)
        df_gaze = extract_saccades(df_gaze, dist_cm)
        
        # Asegurarnos de que el tiempo de Gaze esté ordenado
        df_gaze = df_gaze.sort_values('system_time_stamp').reset_index(drop=True)
        
        # 2. Reconstruir los ensayos a partir de los marcadores
        trial_starts = df_markers[df_markers['message'].str.contains('TRIAL_START', na=False)]
        
        for idx, t_start_row in trial_starts.iterrows():
            # Extraer info del trial desde el mensaje del marcador
            msg = t_start_row['message']
            parts = {p.split('=')[0]: p.split('=')[1] for p in msg.split() if '=' in p}
            
            # Buscar el siguiente CUE_ON, TARGET_ON, TRIAL_END
            # Filtramos los marcadores desde este start hasta el próximo start
            next_start_idx = trial_starts.index[trial_starts.index > idx].min()
            if pd.isna(next_start_idx):
                next_start_idx = df_markers.index.max() + 1
                
            trial_msgs = df_markers.loc[idx:next_start_idx-1]
            
            cue_row = trial_msgs[trial_msgs['message'].str.contains('CUE_ON', na=False)]
            target_row = trial_msgs[trial_msgs['message'].str.contains('TARGET_ON', na=False)]
            end_row = trial_msgs[trial_msgs['message'].str.contains('TRIAL_END', na=False)]
            
            if cue_row.empty or target_row.empty or end_row.empty:
                continue
                
            t_cue = cue_row.iloc[0]['tobii_system_time_us']
            t_target = target_row.iloc[0]['tobii_system_time_us']
            t_end = end_row.iloc[0]['tobii_system_time_us']
            
            # Extraer Gaze Data para las ventanas
            # Ventana 1: Anticipatoria (Cue -> Target)
            w1 = df_gaze[(df_gaze['system_time_stamp'] >= t_cue) & (df_gaze['system_time_stamp'] < t_target)]
            
            # Ventana 2: Reacción (Target -> End)
            w2 = df_gaze[(df_gaze['system_time_stamp'] >= t_target) & (df_gaze['system_time_stamp'] <= t_end)]
            
            # Baseline pupila (-200ms a Cue)
            t_baseline = t_cue - 200000 # 200ms en microsegundos
            w_base = df_gaze[(df_gaze['system_time_stamp'] >= t_baseline) & (df_gaze['system_time_stamp'] < t_cue)]
            
            # Filtro 1: Atención Abierta en Ventana 1 (Saccade o desviación > 1.5 grados)
            overt_violation = False
            if not w1.empty:
                # Si se aleja más de 1.5 grados del centro
                if w1['dist_from_center_deg'].max() > 1.5:
                    overt_violation = True
            
            # Oculometría Fina en Ventana 2 (Covert Posner)
            overt_break_w2 = False
            microsaccade_count = 0
            
            if not w2.empty:
                # 1. Comprobar si hay Overt Break (foveación a la caja)
                w2_valid = w2.dropna(subset=['dist_from_center_deg'])
                if not w2_valid.empty and w2_valid['dist_from_center_deg'].max() > 2.0:
                    overt_break_w2 = True
                
                # 2. Contar Microsacádicos (picos de vel > 30, confinados a < 2.0 grados)
                # Solo tiene sentido si no rompieron la fijación
                if not overt_break_w2:
                    is_sac = w2['is_saccade'].to_numpy().astype(int)
                    diffs = np.diff(is_sac, prepend=0, append=0)
                    starts = np.where(diffs == 1)[0]
                    ends = np.where(diffs == -1)[0]
                    
                    for s_idx, e_idx in zip(starts, ends):
                        s_real = max(0, s_idx - 1)
                        e_real = min(len(w2) - 1, e_idx)
                        
                        start_x = w2['deg_x'].iloc[s_real]
                        start_y = w2['deg_y'].iloc[s_real]
                        end_x = w2['deg_x'].iloc[e_real]
                        end_y = w2['deg_y'].iloc[e_real]
                        
                        amp = np.sqrt((end_x - start_x)**2 + (end_y - start_y)**2)
                        
                        # Es un microsacádico si superó 30deg/s pero no viajó más de 2 grados
                        if amp < 2.0:
                            microsaccade_count += 1
            
            # Pupila
            pupil_base = w_base['pupil_filtered'].mean() if not w_base.empty else np.nan
            pupil_post = w2['pupil_filtered'].mean() if not w2.empty else np.nan
            
            # RT manual (del CSV de trials). Asumimos que están en el mismo orden
            # O podemos sacarlo de los tiempos si tenemos el evento de botón, pero
            # en results.csv tenemos 'key_resp.rt'. Usaremos el índice del df_trials temporalmente
            trial_idx = len(all_trials) # Aproximación si no hay ensayos perdidos
            
            trial_data = {
                'subject_id': subject_id,
                'alert': parts.get('alert'),
                'cue': parts.get('cue'),
                'tloc': parts.get('tloc'),
                'ior': parts.get('ior'),
                'overt_violation_w1': overt_violation,
                'overt_break_w2': overt_break_w2,
                'microsaccade_count': microsaccade_count,
                'pupil_baseline': pupil_base,
                'pupil_post': pupil_post,
                'pupil_delta': pupil_post - pupil_base if pd.notna(pupil_base) and pd.notna(pupil_post) else np.nan
            }
            
            # Try to get behavioral RT from df_trials based on the condition match
            # This is a bit heuristic if trials are dropped, but PsychoPy usually outputs
            # exactly the same number of rows as TRIAL_STARTs.
            try:
                # Filtrar nans de trial df para rt
                # PsychoPy guarda todos los trials, iteramos en el mismo orden
                row_trial = df_trials.iloc[len([t for t in all_trials if t['subject_id'] == subject_id])]
                
                # Buscar dinámicamente el nombre de la columna RT
                rt_col = 'rt' if 'rt' in row_trial else 'key_resp.rt' if 'key_resp.rt' in row_trial else None
                if rt_col and pd.notna(row_trial[rt_col]):
                    trial_data['manual_rt_ms'] = row_trial[rt_col] * 1000.0
                else:
                    trial_data['manual_rt_ms'] = np.nan
                    
                trial_data['correct'] = row_trial['correct'] if 'correct' in row_trial else np.nan
            except IndexError:
                trial_data['manual_rt_ms'] = np.nan
                trial_data['correct'] = np.nan
                
            all_trials.append(trial_data)
            
    # Save FULL dataset
    df_full = pd.DataFrame(all_trials)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    full_output_file = output_file.replace("clean_dataset", "full_dataset")
    df_full.to_csv(full_output_file, index=False)
    
    # Apply strict filters to create the clean dataset
    # 1. No overt violation in Window 1 (maintaining fixation)
    # 2. No overt break in Window 2 (no foveating to the target)
    # 3. Valid behavioral RTs (between 150ms and 3000ms)
    df_clean = df_full[
        (~df_full['overt_violation_w1']) & 
        (~df_full['overt_break_w2']) &
        (df_full['manual_rt_ms'] >= 150) &
        (df_full['manual_rt_ms'] <= 3000)
    ].copy()
    
    # Save CLEAN dataset
    df_clean.to_csv(output_file, index=False)
    
    print(f"\n=========================================")
    print(f"Dataset Full construido con {len(df_full)} ensayos.")
    print(f"Dataset Clean guardado con {len(df_clean)} ensayos válidos.")
    print(f"Archivos guardados en: {os.path.dirname(output_file)}")
    
    # Imprimir estadísticas de validación
    valid_trials = df_full[~df_full['overt_violation_w1']]
    print(f"Ensayos Válidos (Covert maintained in W1): {len(valid_trials)} / {len(df_full)}")
    w2_breaks = valid_trials['overt_break_w2'].sum()
    print(f"Ensayos con Overt Break en W2 (miraron al target): {w2_breaks} ({(w2_breaks/len(valid_trials))*100:.1f}%)")
    covert_trials = valid_trials[~valid_trials['overt_break_w2']]
    print(f"Ensayos Puros Covert (W1 y W2): {len(covert_trials)}")
    print(f"Media Microsacádicos en ensayos Covert: {covert_trials['microsaccade_count'].mean():.2f} por ensayo")

if __name__ == "__main__":
    RAW_DIR = "/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/00.raw/clean_subjects"
    OUT_FILE = "/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/01.preprocessed/posner_clean_dataset.csv"
    
    build_dataset(RAW_DIR, OUT_FILE)
