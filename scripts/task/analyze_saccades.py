"""
Análisis de Sacádicos Offline para Experimento de Posner
==========================================================

Script para detectar movimientos sacádicos en datos de eye-tracking
recolectados durante el paradigma de Posner.

Implementa el algoritmo I-VT (Identification by Velocity Threshold)
y sincroniza los sacádicos detectados con los eventos del experimento.

Uso:
    python analyze_saccades.py posner_P001_20 26-02-16_14-30
"""

import pandas as pd
import numpy as np
import math
import os
import sys
import json
from datetime import datetime


# =========================
# CONFIGURACIÓN
# =========================

# Par\u00e1metros de la pantalla (se autocargan desde calibration file)
SCREEN_WIDTH_CM = None
SCREEN_HEIGHT_CM = None
SCREEN_WIDTH_PX = None
SCREEN_HEIGHT_PX = None
VIEWING_DISTANCE_CM = None

# Detecci\u00f3n de sacádicos (I-VT)
VELOCITY_THRESHOLD = 30.0  # deg/s (estándar en literatura)
MIN_DURATION_MS = 10       # Duración mínima de sacádico
MAX_DURATION_MS = 150      # Duración máxima de sacádico
MIN_AMPLITUDE_DEG = 0.5    # Amplitud mínima en grados


# =========================
# FUNCIONES DE CONVERSIÓN
# =========================

def pixels_to_cm(pixels, screen_width_px, screen_width_cm):
    """Convierte píxeles a centímetros"""
    cm_per_pixel = screen_width_cm / screen_width_px
    return pixels * cm_per_pixel


def cm_to_degrees(cm, viewing_distance_cm):
    """Convierte cm en la pantalla a grados de ángulo visual"""
    return 2 * math.degrees(math.atan(cm / (2 * viewing_distance_cm)))


def norm_to_pixels(norm_coord, screen_width_px, screen_height_px):
    """Convierte coordenadas normalizadas (0-1) a píxeles"""
    x_norm, y_norm = norm_coord
    x_px = x_norm * screen_width_px
    y_px = y_norm * screen_height_px
    return x_px, y_px


def distance_in_degrees(x1_norm, y1_norm, x2_norm, y2_norm,
                       screen_width_px, screen_height_px,
                       screen_width_cm, viewing_distance_cm):
    """
    Calcula distancia entre dos puntos en grados de ángulo visual.
    viewing_distance_cm puede ser un valor fijo o la distancia promedio de los dos puntos.
    """
    # A píxeles
    x1_px, y1_px = norm_to_pixels((x1_norm, y1_norm), screen_width_px, screen_height_px)
    x2_px, y2_px = norm_to_pixels((x2_norm, y2_norm), screen_width_px, screen_height_px)
    
    # Distancia euclidiana en píxeles
    dist_px = math.sqrt((x2_px - x1_px)**2 + (y2_px - y1_px)**2)
    
    # A cm
    dist_cm = pixels_to_cm(dist_px, screen_width_px, screen_width_cm)
    
    # A grados (usando la distancia de viewing proporcionada)
    dist_deg = cm_to_degrees(dist_cm, viewing_distance_cm)
    
    return dist_deg


def calculate_velocity(x1, y1, x2, y2, dt_ms, dist1_cm=None, dist2_cm=None):
    """
    Calcula velocidad angular entre dos samples.
    Si se proporcionan dist1_cm y dist2_cm, usa el promedio de ambos.
    Si no, usa la distancia de calibración global.
    Retorna velocidad en deg/s
    """
    global SCREEN_WIDTH_PX, SCREEN_HEIGHT_PX, SCREEN_WIDTH_CM, VIEWING_DISTANCE_CM
    
    if dt_ms == 0:
        return 0.0
    
    # Usar distancia dinámica si está disponible
    if dist1_cm is not None and dist2_cm is not None:
        avg_distance = (dist1_cm + dist2_cm) / 2.0
    else:
        avg_distance = VIEWING_DISTANCE_CM
    
    dist_deg = distance_in_degrees(
        x1, y1, x2, y2,
        SCREEN_WIDTH_PX, SCREEN_HEIGHT_PX,
        SCREEN_WIDTH_CM, avg_distance
    )
    
    dt_s = dt_ms / 1000.0
    velocity = dist_deg / dt_s
    
    return velocity


# =========================
# CARGA DE DATOS
# =========================

def load_calibration_params(calibration_file):
    """Carga parámetros de calibración (monitor y distancia)"""
    global SCREEN_WIDTH_CM, SCREEN_HEIGHT_CM
    global SCREEN_WIDTH_PX, SCREEN_HEIGHT_PX
    global VIEWING_DISTANCE_CM
    
    if not os.path.exists(calibration_file):
        print(f"ADVERTENCIA: No se encontró archivo de calibración {calibration_file}")
        print("Usando valores por defecto (¡puede ser impreciso!)")
        SCREEN_WIDTH_CM = 30.0
        SCREEN_HEIGHT_CM = 17.0
        SCREEN_WIDTH_PX = 1920
        SCREEN_HEIGHT_PX = 1080
        VIEWING_DISTANCE_CM = 60.0
        return False
    
    with open(calibration_file, 'r', encoding='utf-8') as f:
        cal_data = json.load(f)
    
    monitor = cal_data.get('monitor', {})
    viewing_dist = cal_data.get('viewing_distance', {})
    
    SCREEN_WIDTH_CM = monitor.get('width_cm', 30.0)
    SCREEN_HEIGHT_CM = monitor.get('height_cm', 17.0)
    SCREEN_WIDTH_PX = monitor.get('width_px', 1920)
    SCREEN_HEIGHT_PX = monitor.get('height_px', 1080)
    VIEWING_DISTANCE_CM = viewing_dist.get('mean_cm', 60.0)
    
    print(f"Parámetros cargados de calibración:")
    print(f"  Monitor: {SCREEN_WIDTH_CM} × {SCREEN_HEIGHT_CM} cm ({SCREEN_WIDTH_PX} × {SCREEN_HEIGHT_PX} px)")
    print(f"  Distancia: {VIEWING_DISTANCE_CM:.1f} cm")
    
    return True


def load_gaze_data(gaze_file):
    """Carga datos crudos de eye-tracking"""
    print(f"Cargando datos de mirada: {gaze_file}")
    df = pd.read_csv(gaze_file)
    print(f"  {len(df)} samples cargados")
    return df


def load_markers(marker_file):
    """Carga marcadores de eventos del experimento"""
    print(f"Cargando marcadores: {marker_file}")
    df = pd.read_csv(marker_file)
    print(f"  {len(df)} marcadores cargados")
    return df


# =========================
# PREPROCESAMIENTO
# =========================

def preprocess_gaze(gaze_df):
    """
    Prepara datos de mirada para análisis:
    - Calcula coordenadas promedio binoculares
    - Extrae distancia de viewing en tiempo real (Z)
    - Detecta parpadeos
    - Calcula timestamps relativos en ms
    """
    print("Preprocesando datos de mirada...")
    
    # Timestamp en ms (Tobii usa microsegundos)
    if 'system_time_stamp' in gaze_df.columns:
        t0 = gaze_df['system_time_stamp'].iloc[0]
        gaze_df['time_ms'] = (gaze_df['system_time_stamp'] - t0) / 1000.0
    else:
        # Fallback: asumir 120Hz
        gaze_df['time_ms'] = np.arange(len(gaze_df)) * (1000.0 / 120.0)
    
    # Coordenadas promedio binoculares
    def safe_mean(vals):
        valid = [v for v in vals if pd.notna(v) and not np.isnan(v)]
        return np.mean(valid) if valid else np.nan
    
    gaze_df['x'] = gaze_df.apply(
        lambda row: safe_mean([
            row.get('left_gaze_point_on_display_area_0', np.nan),
            row.get('right_gaze_point_on_display_area_0', np.nan)
        ]), axis=1
    )
    
    gaze_df['y'] = gaze_df.apply(
        lambda row: safe_mean([
            row.get('left_gaze_point_on_display_area_1', np.nan),
            row.get('right_gaze_point_on_display_area_1', np.nan)
        ]), axis=1
    )
    
    # Extraer distancia de viewing en tiempo real (coordenada Z del gaze_origin)
    gaze_df['distance_cm'] = gaze_df.apply(
        lambda row: safe_mean([
            row.get('left_gaze_origin_in_user_coordinate_system_2', np.nan) / 10.0,  # mm → cm
            row.get('right_gaze_origin_in_user_coordinate_system_2', np.nan) / 10.0
        ]), axis=1
    )
    
    # Detectar parpadeos/datos faltantes
    gaze_df['is_valid'] = pd.notna(gaze_df['x']) & pd.notna(gaze_df['y']) & pd.notna(gaze_df['distance_cm'])
    
    valid_count = gaze_df['is_valid'].sum()
    total = len(gaze_df)
    print(f"  Samples válidos: {valid_count}/{total} ({100*valid_count/total:.1f}%)")
    
    # Estadísticas de distancia
    if valid_count > 0:
        valid_distances = gaze_df[gaze_df['is_valid']]['distance_cm']
        print(f"  Distancia de viewing:")
        print(f"    Media: {valid_distances.mean():.1f} cm")
        print(f"    Rango: {valid_distances.min():.1f} - {valid_distances.max():.1f} cm")
        print(f"    Desv. Est.: {valid_distances.std():.1f} cm")
    
    return gaze_df


# =========================
# DETECCIÓN DE SACÁDICOS (I-VT)
# =========================

def detect_saccades(gaze_df):
    """
    Detecta sacádicos usando algoritmo I-VT (Velocity Threshold)
    Retorna DataFrame con sacádicos detectados
    """
    print(f"\nDetectando sacádicos (umbral: {VELOCITY_THRESHOLD}°/s)...")
    
    saccades = []
    in_saccade = False
    saccade_start_idx = None
    
    for i in range(1, len(gaze_df)):
        row_prev = gaze_df.iloc[i-1]
        row_curr = gaze_df.iloc[i]
        
        # Saltar si datos inválidos
        if not (row_prev['is_valid'] and row_curr['is_valid']):
            if in_saccade:
                # Terminar sacádico por pérdida de señal
                in_saccade = False
            continue
        
        # Calcular velocidad con distancia dinámica
        x1, y1 = row_prev['x'], row_prev['y']
        x2, y2 = row_curr['x'], row_curr['y']
        dist1 = row_prev['distance_cm']
        dist2 = row_curr['distance_cm']
        dt_ms = row_curr['time_ms'] - row_prev['time_ms']
        
        if dt_ms <= 0:
            continue
        
        velocity = calculate_velocity(x1, y1, x2, y2, dt_ms, dist1, dist2)
        
        # Detectar inicio/fin de sacádico
        if velocity > VELOCITY_THRESHOLD:
            if not in_saccade:
                # Inicio de sacádico
                in_saccade = True
                saccade_start_idx = i - 1
        else:
            if in_saccade:
                # Fin de sacádico
                in_saccade = False
                saccade_end_idx = i - 1
                
                # Validar sacádico
                saccade_data = validate_saccade(gaze_df, saccade_start_idx, saccade_end_idx)
                if saccade_data:
                    saccades.append(saccade_data)
    
    # Convertir a DataFrame
    if saccades:
        sacc_df = pd.DataFrame(saccades)
        print(f"  {len(sacc_df)} sacádicos detectados")
        print(f"  Duración promedio: {sacc_df['duration_ms'].mean():.1f} ms")
        print(f"  Amplitud promedio: {sacc_df['amplitude_deg'].mean():.2f}°")
        print(f"  Velocidad pico promedio: {sacc_df['peak_velocity_deg_s'].mean():.1f}°/s")
        return sacc_df
    else:
        print("  No se detectaron sacádicos")
        return pd.DataFrame()


def validate_saccade(gaze_df, start_idx, end_idx):
    """
    Valida un sacádico candidato y calcula sus métricas
    Retorna dict con datos del sacádico o None si no es válido
    """
    # Extraer segmento
    segment = gaze_df.iloc[start_idx:end_idx+1]
    
    # Duración
    duration_ms = segment['time_ms'].iloc[-1] - segment['time_ms'].iloc[0]
    
    if duration_ms < MIN_DURATION_MS or duration_ms > MAX_DURATION_MS:
        return None
    
    # Amplitud (distancia entre inicio y fin) con distancia dinámica
    x_start, y_start = segment.iloc[0]['x'], segment.iloc[0]['y']
    x_end, y_end = segment.iloc[-1]['x'], segment.iloc[-1]['y']
    dist_start = segment.iloc[0]['distance_cm']
    dist_end = segment.iloc[-1]['distance_cm']
    avg_dist = (dist_start + dist_end) / 2.0
    
    amplitude = distance_in_degrees(
        x_start, y_start, x_end, y_end,
        SCREEN_WIDTH_PX, SCREEN_HEIGHT_PX,
        SCREEN_WIDTH_CM, avg_dist
    )
    
    if amplitude < MIN_AMPLITUDE_DEG:
        return None
    
    # Velocidad pico con distancia dinámica
    peak_velocity = 0.0
    for i in range(len(segment) - 1):
        row1 = segment.iloc[i]
        row2 = segment.iloc[i+1]
        dt_ms = row2['time_ms'] - row1['time_ms']
        if dt_ms > 0:
            vel = calculate_velocity(row1['x'], row1['y'], row2['x'], row2['y'], dt_ms,
                                   row1['distance_cm'], row2['distance_cm'])
            if vel > peak_velocity:
                peak_velocity = vel
    
    # Dirección (ángulo en grados)
    dx = x_end - x_start
    dy = y_end - y_start
    direction_deg = math.degrees(math.atan2(dy, dx))
    
    return {
        'onset_ms': segment.iloc[0]['time_ms'],
        'offset_ms': segment.iloc[-1]['time_ms'],
        'duration_ms': duration_ms,
        'amplitude_deg': amplitude,
        'peak_velocity_deg_s': peak_velocity,
        'direction_deg': direction_deg,
        'start_x': x_start,
        'start_y': y_start,
        'end_x': x_end,
        'end_y': y_end
    }


# =========================
# SINCRONIZACIÓN CON EVENTOS
# =========================

def assign_trials_to_saccades(saccades_df, markers_df):
    """
    Asigna cada sacádico a un trial y fase del experimento
    usando los marcadores temporales
    """
    print("\nSincronizando sacádicos con eventos del experimento...")
    
    if saccades_df.empty:
        return saccades_df
    
    # Convertir psychopy_time_s de marcadores a ms
    # Necesitamos mapear psychopy time a system time del tobii
    # Esto es complejo... vamos a asumir que el primer marker corresponde al primer sample
    
    # Estrategia simplificada: asignar trials basado en TRIAL_START y TRIAL_END
    trial_periods = []
    current_trial = None
    
    for _, marker in markers_df.iterrows():
        msg = marker['message']
        time_s = marker['psychopy_time_s']
        
        if 'TRIAL_START' in msg:
            # Extraer parámetros del trial
            parts = msg.split()
            params = {}
            for part in parts[1:]:
                if '=' in part:
                    key, val = part.split('=')
                    params[key] = val
            
            current_trial = {
                'start_time_s': time_s,
                'params': params,
                'phases': []
            }
            
        elif current_trial:
            # Agregar fases
            if 'CUE_ON' in msg:
                current_trial['phases'].append(('cue', time_s))
            elif 'TARGET_ON' in msg:
                current_trial['phases'].append(('target', time_s))
            elif 'TRIAL_END' in msg:
                current_trial['end_time_s'] = time_s
                trial_periods.append(current_trial)
                current_trial = None
    
    # Debido a la complejidad de mapear tiempos de PsychoPy a Tobii,
    # por ahora solo numeramos sacádicos secuencialmente
    # El usuario puede hacer sync manual usando timestamps
    
    saccades_df['trial_num'] = -1  # -1 = sin asignar
    saccades_df['phase'] = 'unknown'
    
    print(f"  Nota: Sincronización temporal PsychoPy-Tobii requiere mapping manual")
    print(f"  Los sacádicos están listados con timestamps absolutos para análisis offline")
    
    return saccades_df


# =========================
# PROGRAMA PRINCIPAL
# =========================

def main():
    if len(sys.argv) < 2:
        print("Uso: python analyze_saccades.py <base_filename>")
        print("Ejemplo: python analyze_saccades.py posner_P001_2026-02-16_14-30")
        sys.exit(1)
    
    base_filename = sys.argv[1]
    
    # Nombres de archivos
    gaze_file = f"{base_filename}_gaze_samples.csv"
    marker_file = f"{base_filename}_markers.csv"
    calibration_file = f"calibration_{base_filename.split('_')[1]}_{' _'.join(base_filename.split('_')[2:])}.json"
    output_file = f"saccades_{base_filename.split('_')[1]}_{' _'.join(base_filename.split('_')[2:])}.csv"
    
    print("="*60)
    print("ANÁLISIS DE SACÁDICOS - Experimento de Posner")
    print("="*60)
    print(f"Archivo base: {base_filename}\n")
    
    # 1. Cargar parámetros de calibración
    load_calibration_params(calibration_file)
    
    # 2. Cargar datos
    if not os.path.exists(gaze_file):
        print(f"ERROR: No se encuentra {gaze_file}")
        sys.exit(1)
    
    gaze_df = load_gaze_data(gaze_file)
    
    if os.path.exists(marker_file):
        markers_df = load_markers(marker_file)
    else:
        print(f"ADVERTENCIA: No se encuentra {marker_file}")
        markers_df = pd.DataFrame()
    
    # 3. Preprocesar
    gaze_df = preprocess_gaze(gaze_df)
    
    # 4. Detectar sacádicos
    saccades_df = detect_saccades(gaze_df)
    
    if saccades_df.empty:
        print("\nNo se detectaron sacádicos. Verifica los datos y parámetros.")
        sys.exit(0)
    
    # 5. Sincronizar con trials
    if not markers_df.empty:
        saccades_df = assign_trials_to_saccades(saccades_df, markers_df)
    
    # 6. Guardar resultados
    saccades_df.to_csv(output_file, index=False)
    print(f"\n✓ Resultados guardados en: {output_file}")
    
    # 7. Resumen estadístico
    print("\n" + "="*60)
    print("RESUMEN ESTADÍSTICO")
    print("="*60)
    print(f"Total de sacádicos: {len(saccades_df)}")
    print(f"\nDuración (ms):")
    print(f"  Media: {saccades_df['duration_ms'].mean():.1f}")
    print(f"  Mediana: {saccades_df['duration_ms'].median():.1f}")
    print(f"  Rango: {saccades_df['duration_ms'].min():.1f} - {saccades_df['duration_ms'].max():.1f}")
    print(f"\nAmplitud (grados):")
    print(f"  Media: {saccades_df['amplitude_deg'].mean():.2f}")
    print(f"  Mediana: {saccades_df['amplitude_deg'].median():.2f}")
    print(f"  Rango: {saccades_df['amplitude_deg'].min():.2f} - {saccades_df['amplitude_deg'].max():.2f}")
    print(f"\nVelocidad Pico (°/s):")
    print(f"  Media: {saccades_df['peak_velocity_deg_s'].mean():.1f}")
    print(f"  Mediana: {saccades_df['peak_velocity_deg_s'].median():.1f}")
    print(f"  Rango: {saccades_df['peak_velocity_deg_s'].min():.1f} - {saccades_df['peak_velocity_deg_s'].max():.1f}")
    print("="*60)


if __name__ == "__main__":
    main()
