"""
Módulo de calibración para Tobii Pro Fusion
Incluye: visualización de posición de cabeza, calibración de 9 puntos,
cálculo de métricas de calidad, y estimación de distancia de viewing.
"""

import tobii_research as tr
from psychopy import visual, event, core
import math
import json
import numpy as np
from datetime import datetime


# =========================
# CONFIGURACIÓN
# =========================
CALIBRATION_POINTS = [
    (0.5, 0.5),   # Centro
    (0.1, 0.1),   # Superior izquierda
    (0.9, 0.1),   # Superior derecha
    (0.9, 0.9),   # Inferior derecha
    (0.1, 0.9),   # Inferior izquierda
    (0.5, 0.1),   # Centro superior
    (0.9, 0.5),   # Centro derecha
    (0.5, 0.9),   # Centro inferior
    (0.1, 0.5),   # Centro izquierda
]

# Umbrales de calidad
QUALITY_THRESHOLDS = {
    'strict': 0.8,
    'standard': 1.0,
    'relaxed': 1.5,
    'permissive': 2.0
}

QUALITY_THRESHOLD = QUALITY_THRESHOLDS['standard']  # 1° estricto
MIN_POINTS_COLLECTED = 6  # De 9 puntos
MAX_ERROR_PER_POINT = 2.0  # Grados
MAX_POOR_POINTS = 2  # Máximo de puntos con error > MAX_ERROR_PER_POINT
MAX_EYE_DIFFERENCE = 1.0  # Diferencia máxima entre ojos (grados)

# Estética
POINT_SIZE = 20  # px
POINT_SHRINK_SIZE = 8  # px durante animación
ANIMATION_DURATION = 0.6  # s
HEAD_BOX_COLOR = "white"
HEAD_BOX_SIZE = (200, 300)  # px


# =========================
# FUNCIONES DE GEOMETRÍA
# =========================
def pixels_to_degrees(pixels, monitor_width_cm, monitor_width_px, distance_cm):
    """Convierte distancia en píxeles a grados de ángulo visual"""
    cm_per_pixel = monitor_width_cm / monitor_width_px
    size_cm = pixels * cm_per_pixel
    degrees = 2 * math.degrees(math.atan(size_cm / (2 * distance_cm)))
    return degrees


def compute_point_error_degrees(point_norm, calibration_data, monitor_width_cm, 
                                 monitor_width_px, distance_cm):
    """
    Calcula el error en grados entre un punto de calibración y
    los datos reales recolectados para ese punto
    """
    errors = []
    
    for sample in calibration_data:
        # Calcular distancia en coordenadas normalizadas
        dx = sample['x'] - point_norm[0]
        dy = sample['y'] - point_norm[1]
        
        # Convertir a píxeles
        dx_px = dx * monitor_width_px
        dy_px = dy * monitor_width_px  # Asume square pixels
        
        # Distancia euclidiana en píxeles
        dist_px = math.sqrt(dx_px**2 + dy_px**2)
        
        # Convertir a grados
        dist_deg = pixels_to_degrees(dist_px, monitor_width_cm, 
                                     monitor_width_px, distance_cm)
        errors.append(dist_deg)
    
    return np.mean(errors) if errors else None


# =========================
# ESTIMACIÓN DE DISTANCIA
# =========================
def estimate_viewing_distance(eyetracker, duration=2.0):
    """
    Estima la distancia de viewing promedio del participante
    recolectando samples durante 'duration' segundos
    """
    print(f"Estimando distancia de viewing ({duration}s)...")
    distances = []
    
    # Callback temporal
    def temp_callback(gaze_data):
        for eye in ['left', 'right']:
            key = f'{eye}_gaze_origin_in_user_coordinate_system'
            origin = gaze_data.get(key, None)
            if origin and len(origin) >= 3:
                z_mm = origin[2]  # Coordenada Z en mm
                if z_mm > 0:  # Válido
                    distances.append(z_mm)
    
    # Suscribirse temporalmente
    eyetracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, temp_callback, as_dictionary=True)
    core.wait(duration)
    eyetracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, temp_callback)
    
    if distances:
        median_mm = float(np.median(distances))
        std_mm = float(np.std(distances))
        median_cm = median_mm / 10.0
        std_cm = std_mm / 10.0
        print(f"Distancia estimada: {median_cm:.1f} ± {std_cm:.1f} cm")
        return {
            'mean_cm': median_cm,
            'std_cm': std_cm,
            'samples_used': len(distances)
        }
    else:
        print("ADVERTENCIA: No se pudo estimar distancia (sin samples válidos)")
        return {
            'mean_cm': 60.0,  # Default
            'std_cm': 0.0,
            'samples_used': 0
        }


# =========================
# VISUALIZACIÓN DE POSICIÓN DE CABEZA
# =========================
def show_head_position(win, eyetracker, monitor_obj):
    """
    Muestra retroalimentación minimalista sobre la posición de la cabeza:
    - Indicadores de validez de tracking (verde/rojo)
    - Indicador de distancia (se pone verde cuando está OK)
    - Burbuja de mirada fucsia
    Usuario presiona ESPACIO cuando está bien posicionado
    """
    # Instrucciones
    instruction = visual.TextStim(
        win, 
        text="Posiciónate de manera que:\\n\\n"\
             "- Los indicadores de ojos (I/D) estén en VERDE\\n"\
             "- El indicador de distancia esté en VERDE\\n\\n"\
             "Presiona ESPACIO cuando estés listo",
        pos=(0, 0.35),
        height=0.03,
        color="white",
        wrapWidth=1.5
    )
    
    # Indicadores de tracking de ojos
    left_eye_indicator = visual.Circle(win, radius=0.02, pos=(-0.15, 0.15), 
                                       fillColor="red", lineColor="white", lineWidth=3)
    right_eye_indicator = visual.Circle(win, radius=0.02, pos=(0.15, 0.15), 
                                        fillColor="red", lineColor="white", lineWidth=3)
    
    left_label = visual.TextStim(win, text="OJO IZQ", pos=(-0.15, 0.10), 
                                 height=0.025, color="white", bold=True)
    right_label = visual.TextStim(win, text="OJO DER", pos=(0.15, 0.10), 
                                  height=0.025, color="white", bold=True)
    
    # Indicador de distancia (grande y centrado)
    distance_indicator = visual.Circle(win, radius=0.08, pos=(0, -0.10),
                                      fillColor="red", lineColor="white", 
                                      lineWidth=4, opacity=0.8)
    
    distance_text = visual.TextStim(win, text="", pos=(0, -0.10), 
                                    height=0.04, color="white", bold=True)
    
    distance_label = visual.TextStim(win, text="DISTANCIA", pos=(0, -0.22),
                                    height=0.025, color="white")
    
    # Burbuja de mirada en rosa fucsia (con smoothing)
    gaze_bubble = visual.Circle(
        win,
        radius=0.025,
        fillColor="#FF00FF",
        lineColor="#FF00FF",
        opacity=0.6,
        pos=(0, 0)
    )
    
    # Setup temporal para tracking
    current_sample = [None]
    
    def temp_callback(gaze_data):
        current_sample[0] = gaze_data
    
    eyetracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, temp_callback, as_dictionary=True)
    
    # Variables para smoothing de la mirada
    smoothed_gaze_x = None
    smoothed_gaze_y = None
    SMOOTH_ALPHA_GAZE = 0.3
    
    # Loop de visualización
    clock = core.Clock()
    ready = False
    
    while not ready:
        sample = current_sample[0]
        
        left_valid = False
        right_valid = False
        avg_distance = None
        gaze_x = None
        gaze_y = None
        
        if sample:
            # Check validez de cada ojo
            left_val = sample.get('left_gaze_point_validity', 0)
            right_val = sample.get('right_gaze_point_validity', 0)
            
            left_valid = (left_val == 1)
            right_valid = (right_val == 1)
            
            # Calcular distancia promedio
            distances = []
            for eye in ['left', 'right']:
                origin = sample.get(f'{eye}_gaze_origin_in_user_coordinate_system', None)
                if origin and len(origin) >= 3 and origin[2] > 0:
                    distances.append(origin[2] / 10.0)  # mm a cm
            
            if distances:
                avg_distance = np.mean(distances)
            
            # Obtener posición de mirada convergente para burbuja
            gaze_points = []
            for eye in ['left', 'right']:
                pt = sample.get(f'{eye}_gaze_point_on_display_area', None)
                if pt and len(pt) >= 2:
                    if pt[0] is not None and pt[1] is not None:
                        if not (np.isnan(pt[0]) or np.isnan(pt[1])):
                            gaze_points.append((pt[0], pt[1]))
            
            if gaze_points:
                gaze_x = np.mean([p[0] for p in gaze_points])
                gaze_y = np.mean([p[1] for p in gaze_points])
        
        # Actualizar indicadores de ojos
        left_eye_indicator.fillColor = "green" if left_valid else "red"
        right_eye_indicator.fillColor = "green" if right_valid else "red"
        
        # Actualizar indicador de distancia
        if avg_distance:
            if 50 <= avg_distance <= 70:
                # Rango OK
                distance_indicator.fillColor = "green"
                distance_text.text = f"{avg_distance:.0f} cm\\nOK"
                distance_text.color = "white"
            elif avg_distance < 50:
                # Muy cerca
                distance_indicator.fillColor = "red"
                distance_text.text = f"{avg_distance:.0f} cm\\nLEJOS"
                distance_text.color = "white"
            else:
                # Muy lejos
                distance_indicator.fillColor = "orange"
                distance_text.text = f"{avg_distance:.0f} cm\\nCERCA"
                distance_text.color = "white"
        else:
            distance_indicator.fillColor = "gray"
            distance_text.text = "SIN\\nSEÑAL"
            distance_text.color = "white"
        
        # Aplicar smoothing a la burbuja de mirada
        show_bubble = False
        if gaze_x is not None and gaze_y is not None:
            if smoothed_gaze_x is None:
                smoothed_gaze_x = gaze_x
                smoothed_gaze_y = gaze_y
            else:
                smoothed_gaze_x = SMOOTH_ALPHA_GAZE * gaze_x + (1 - SMOOTH_ALPHA_GAZE) * smoothed_gaze_x
                smoothed_gaze_y = SMOOTH_ALPHA_GAZE * gaze_y + (1 - SMOOTH_ALPHA_GAZE) * smoothed_gaze_y
            
            wpx, hpx = win.size
            aspect = wpx / hpx
            bubble_x = (smoothed_gaze_x - 0.5) * aspect
            bubble_y = (0.5 - smoothed_gaze_y)
            gaze_bubble.pos = (bubble_x, bubble_y)
            show_bubble = True
        
        # ===== DIBUJAR TODO =====
        instruction.draw()
        
        # Indicadores de ojos
        left_eye_indicator.draw()
        right_eye_indicator.draw()
        left_label.draw()
        right_label.draw()
        
        # Indicador de distancia
        distance_indicator.draw()
        distance_text.draw()
        distance_label.draw()
        
        # Burbuja de mirada
        if show_bubble:
            gaze_bubble.draw()
        
        win.flip()
        
        # Check teclas
        keys = event.getKeys(['space', 'escape'])
        if 'space' in keys:
            if left_valid or right_valid:
                ready = True
        if 'escape' in keys:
            eyetracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, temp_callback)
            raise KeyboardInterrupt("Calibración cancelada")
        
        core.wait(0.03)  # ~30 fps
    
    eyetracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, temp_callback)
    print("Posición de cabeza confirmada")



# =========================
# CALIBRACIÓN DE 9 PUNTOS
# =========================
def calibrate_9_points(win, eyetracker):
    """
    Ejecuta calibración de 9 puntos con animación
    Retorna objeto de calibración de Tobii
    """
    calibration = tr.ScreenBasedCalibration(eyetracker)
    calibration.enter_calibration_mode()
    
    print("Iniciando calibración de 9 puntos...")
    
    # Punto de calibración
    point_outer = visual.Circle(win, radius=POINT_SIZE, fillColor="white", 
                                lineColor="white", units='pix')
    point_inner = visual.Circle(win, radius=POINT_SIZE//4, fillColor="red", 
                                lineColor="red", units='pix')
    
    collected_points = 0
    
    for i, (x, y) in enumerate(CALIBRATION_POINTS):
        print(f"  Punto {i+1}/9: ({x:.1f}, {y:.1f})")
        
        # Convertir coordenadas normalizadas a píxeles de ventana
        # PsychoPy usa coordenadas con origen en centro, Tobii en esquina superior izq
        wpx, hpx = win.size
        pos_x = (x - 0.5) * wpx
        pos_y = (0.5 - y) * hpx
        
        point_outer.pos = (pos_x, pos_y)
        point_inner.pos = (pos_x, pos_y)
        
        # Animación de atracción (shrink)
        clock = core.Clock()
        while clock.getTime() < ANIMATION_DURATION:
            t = clock.getTime() / ANIMATION_DURATION
            current_size = POINT_SIZE - (POINT_SIZE - POINT_SHRINK_SIZE) * t
            point_outer.radius = current_size
            point_outer.draw()
            point_inner.draw()
            win.flip()
        
        # Colectar datos en este punto
        try:
            collect_result = calibration.collect_data(x, y)
            if collect_result == tr.CALIBRATION_STATUS_SUCCESS:
                collected_points += 1
                print(f"    ✓ Punto recolectado")
            else:
                print(f"    ✗ Fallo en recolección: {collect_result}")
        except Exception as e:
            print(f"    ✗ Error: {e}")
        
        core.wait(0.2)  # Pausa entre puntos
        
        # Check escape
        if 'escape' in event.getKeys(['escape']):
            calibration.leave_calibration_mode()
            raise KeyboardInterrupt("Calibración cancelada")
    
    print(f"Puntos recolectados: {collected_points}/{len(CALIBRATION_POINTS)}")
    
    if collected_points < MIN_POINTS_COLLECTED:
        calibration.leave_calibration_mode()
        return None, f"Muy pocos puntos recolectados ({collected_points}/{MIN_POINTS_COLLECTED} mínimo)"
    
    # Computar calibración
    print("Computando calibración...")
    try:
        calibration_result = calibration.compute_and_apply()
        calibration.leave_calibration_mode()
        print("Calibración aplicada")
        return calibration_result, None
    except Exception as e:
        calibration.leave_calibration_mode()
        return None, f"Error al computar calibración: {e}"


# =========================
# EVALUACIÓN DE CALIDAD
# =========================
def evaluate_calibration_quality(calibration_result, monitor_width_cm, 
                                  monitor_width_px, distance_cm):
    """
    Evalúa la calidad de la calibración y decide si es aceptable
    Retorna (passed, stats)
    """
    if calibration_result is None:
        return False, {"error": "No calibration result"}
    
    if calibration_result.status != tr.CALIBRATION_STATUS_SUCCESS:
        return False, {"error": f"Calibration status: {calibration_result.status}"}
    
    # Extraer datos de calibración
    cal_points = calibration_result.calibration_points
    
    if not cal_points:
        return False, {"error": "No calibration points in result"}
    
    # Analizar cada punto
    points_quality = []
    left_errors = []
    right_errors = []
    poor_points = 0
    
    for cp in cal_points:
        point_pos = cp.position_on_display_area
        
        # Datos del ojo izquierdo
        left_samples = cp.calibration_samples
        if left_samples:
            left_data = []
            for sample in left_samples:
                if sample.left_eye.validity == tr.VALIDITY_VALID_AND_USED:
                    pt = sample.left_eye.position_on_display_area
                    left_data.append({'x': pt[0], 'y': pt[1]})
            
            if left_data:
                left_error = compute_point_error_degrees(
                    point_pos, left_data, monitor_width_cm, 
                    monitor_width_px, distance_cm
                )
                if left_error is not None:
                    left_errors.append(left_error)
        
        # Datos del ojo derecho
        if left_samples:  # mismo array tiene ambos ojos
            right_data = []
            for sample in left_samples:
                if sample.right_eye.validity == tr.VALIDITY_VALID_AND_USED:
                    pt = sample.right_eye.position_on_display_area
                    right_data.append({'x': pt[0], 'y': pt[1]})
            
            if right_data:
                right_error = compute_point_error_degrees(
                    point_pos, right_data, monitor_width_cm, 
                    monitor_width_px, distance_cm
                )
                if right_error is not None:
                    right_errors.append(right_error)
        
        # Error promedio para este punto
        point_errors = []
        if left_errors and left_errors[-1] is not None:
            point_errors.append(left_errors[-1])
        if right_errors and right_errors[-1] is not None:
            point_errors.append(right_errors[-1])
        
        avg_error = np.mean(point_errors) if point_errors else None
        
        if avg_error and avg_error > MAX_ERROR_PER_POINT:
            poor_points += 1
        
        points_quality.append({
            'point': list(point_pos),
            'error_deg': avg_error
        })
    
    # Calcular métricas globales
    mean_left = np.mean(left_errors) if left_errors else None
    mean_right = np.mean(right_errors) if right_errors else None
    
    all_errors = left_errors + right_errors
    mean_error = np.mean(all_errors) if all_errors else None
    
    eye_difference = abs(mean_left - mean_right) if (mean_left and mean_right) else None
    
    stats = {
        'mean_error_deg': float(mean_error) if mean_error else None,
        'left_eye_error_deg': float(mean_left) if mean_left else None,
        'right_eye_error_deg': float(mean_right) if mean_right else None,
        'eye_difference_deg': float(eye_difference) if eye_difference else None,
        'points_collected': len(cal_points),
        'poor_points': poor_points,
        'points_quality': points_quality,
        'threshold_used': QUALITY_THRESHOLD
    }
    
    # Criterios de aprobación
    passed = True
    reasons = []
    
    if mean_error is None:
        passed = False
        reasons.append("No se pudo calcular error promedio")
    elif mean_error > QUALITY_THRESHOLD:
        passed = False
        reasons.append(f"Error promedio ({mean_error:.2f}°) > umbral ({QUALITY_THRESHOLD}°)")
    
    if poor_points > MAX_POOR_POINTS:
        passed = False
        reasons.append(f"Demasiados puntos pobres ({poor_points} > {MAX_POOR_POINTS})")
    
    if eye_difference and eye_difference > MAX_EYE_DIFFERENCE:
        passed = False
        reasons.append(f"Gran diferencia entre ojos ({eye_difference:.2f}° > {MAX_EYE_DIFFERENCE}°)")
    
    stats['passed'] = passed
    stats['rejection_reasons'] = reasons if not passed else []
    
    return passed, stats


# =========================
# FUNCIÓN PRINCIPAL
# =========================
def run_calibration(win, eyetracker, participant_id, monitor_width_cm, 
                   monitor_width_px):
    """
    Ejecuta el flujo completo de calibración:
    1. Muestra posición de cabeza
    2. Estima distancia de viewing
    3. Calibra 9 puntos
    4. Evalúa calidad
    5. Guarda reporte
    
    Retorna: (success: bool, stats: dict)
    """
    print("\n" + "="*60)
    print("INICIANDO CALIBRACIÓN")
    print("="*60)
    
    # 1. Posición de cabeza
    show_head_position(win, eyetracker, None)
    
    # 2. Estimar distancia
    distance_info = estimate_viewing_distance(eyetracker, duration=2.0)
    distance_cm = distance_info['mean_cm']
    
    # 3. Calibración
    calibration_result, error = calibrate_9_points(win, eyetracker)
    
    if error:
        print(f"ERROR en calibración: {error}")
        return False, {'error': error}
    
    # 4. Evaluar calidad
    passed, stats = evaluate_calibration_quality(
        calibration_result, monitor_width_cm, monitor_width_px, distance_cm
    )
    
    # Agregar info de distancia a stats
    stats['viewing_distance'] = distance_info
    stats['participant_id'] = participant_id
    stats['timestamp'] = datetime.now().isoformat()
    
    # 5. Guardar reporte (sin timestamp)
    report_filename = f"calibration_{participant_id}.json"
    
    try:
        with open(report_filename, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"Reporte guardado: {report_filename}")
    except Exception as e:
        print(f"Advertencia: no se pudo guardar reporte: {e}")
    
    # Mostrar resultado
    print("\n" + "-"*60)
    print("RESULTADO DE CALIBRACIÓN")
    print("-"*60)
    print(f"Distancia: {distance_cm:.1f} cm")
    print(f"Puntos recolectados: {stats.get('points_collected', 0)}/9")
    print(f"Error promedio: {stats.get('mean_error_deg', 0):.2f}°")
    print(f"Error ojo izquierdo: {stats.get('left_eye_error_deg', 0):.2f}°")
    print(f"Error ojo derecho: {stats.get('right_eye_error_deg', 0):.2f}°")
    print(f"Umbral: {QUALITY_THRESHOLD}°")
    
    if passed:
        print("\n✓ CALIBRACIÓN APROBADA")
    else:
        print("\n✗ CALIBRACIÓN RECHAZADA")
        for reason in stats.get('rejection_reasons', []):
            print(f"  - {reason}")
        print("\nSe repetirá la calibración...")
    
    print("="*60 + "\n")
    
    return passed, stats
