from psychopy import visual, event, core, data, sound, gui, monitors
import random
import math
import csv
import os
import traceback
import tobii_research as tr
import tobii_calibration

# =========================
# GUARDAR TODO EN LA CARPETA DEL SCRIPT
# =========================
BASEDIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASEDIR)
print("Guardando archivos en:", os.getcwd())

# =========================
# DIÁLOGO DE PARTICIPANTE Y MONITOR
# =========================
# Configurar monitor (persistente entre sesiones)
mon = monitors.Monitor('posner_monitor')
try:
    # Intentar cargar configuración guardada
    mon_width = mon.getWidth()
    if mon_width is None:
        raise ValueError("Monitor no configurado")
    mon_size_pix = mon.getSizePix()
    print(f"Monitor configurado: {mon_width} cm, {mon_size_pix} px")
    need_monitor_config = False
except:
    need_monitor_config = True
    print("Primera ejecución: necesita configurar dimensiones del monitor")

# Diálogo
dlg = gui.Dlg(title="Experimento Posner - Configuración")
dlg.addField('ID Participante:', 'P001')

if need_monitor_config:
    dlg.addText('--- Configuración del Monitor (solo primera vez) ---')
    dlg.addField('Ancho del monitor (cm):', 30.0)
    dlg.addField('Alto del monitor (cm):', 17.0)

dlg_data = dlg.show()

if not dlg.OK:
    print("Cancelado por usuario")
    core.quit()

# Extraer datos
if need_monitor_config:
    participant_id = dlg_data[0]
    monitor_width_cm = float(dlg_data[1])
    monitor_height_cm = float(dlg_data[2])
else:
    participant_id = dlg_data[0]
    monitor_width_cm = mon.getWidth()
    # Calcular altura proporcional si no está guardada
    mon_size_pix = mon.getSizePix()
    if mon_size_pix:
        aspect_ratio = mon_size_pix[1] / mon_size_pix[0]
        monitor_height_cm = monitor_width_cm * aspect_ratio
    else:
        monitor_height_cm = monitor_width_cm * 0.5625  # Asume 16:9

print(f"Participante: {participant_id}")
print(f"Monitor: {monitor_width_cm} × {monitor_height_cm} cm")

# Timestamp para archivos
from datetime import datetime
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

# =========================
# CONFIGURACIÓN GENERAL
# =========================
FULLSCR = True  # cuando ya esté estable, ponlo True
CM = 1 / 10
MM = CM / 10

# TIEMPOS (s)
FORE_MIN = 0.750
FORE_MAX = 1.500
ALERT_DUR = 0.250
POST_TONE = 0.150
CUE_DUR = 0.050
POST_CUE = 0.150
IOR_DELAY = 0.500
TARGET_DUR = 0.200
RESP_TIMEOUT = 3.000
ITI_BLACK = 1.000
ITI_BLOCK = 1.500

# TECLAS
KEY_LEFT = "z"
KEY_RIGHT = "m"
KEY_QUIT = "escape"

# BLOQUES
N_PRACTICE_BLOCKS = 1
N_EXP_BLOCKS = 15

# =========================
# TOBII (SDK) - STREAMING
# =========================
USE_EYETRACKER = True
ET = None
gaze_samples = []   # samples crudos (dict)
markers = []        # (psychopy_time_s, tobii_system_time_us, message)

def isnan(x):
    try:
        return isinstance(x, float) and math.isnan(x)
    except Exception:
        return False

def safe_mean(vals):
    vals2 = [v for v in vals if v is not None and not isnan(v)]
    return sum(vals2) / len(vals2) if vals2 else None

def now_psychopy():
    return core.getTime()

def add_marker(msg):
    """Agrega marcador con timestamp de PsychoPy y Tobii para sincronización"""
    tobii_ts = None
    if gaze_samples:  # Si hay samples, tomar el timestamp del último
        tobii_ts = gaze_samples[-1].get('system_time_stamp', None)
    markers.append((now_psychopy(), tobii_ts, msg))

def tobii_callback(gaze_data):
    # gaze_data ya es dict si usamos as_dictionary=True
    gaze_samples.append(gaze_data)

def start_tobii():
    global ET
    ets = tr.find_all_eyetrackers()
    if not ets:
        return False, "No se detecta ningún Tobii (find_all_eyetrackers vacío)."
    ET = ets[0]
    ET.subscribe_to(tr.EYETRACKER_GAZE_DATA, tobii_callback, as_dictionary=True)
    return True, f"Conectado a {ET.model} ({ET.serial_number})"

def stop_tobii():
    global ET
    if ET is None:
        return
    try:
        ET.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, tobii_callback)
    except Exception:
        pass

def get_last_sample():
    return gaze_samples[-1] if gaze_samples else None

def gaze_norm01_from_sample(smp):
    """
    Devuelve (xN,yN) 0..1 (display area), promedio binocular si hay ambos ojos.
    """
    if smp is None:
        return (None, None)

    xs, ys = [], []
    for key in ("left_gaze_point_on_display_area", "right_gaze_point_on_display_area"):
        v = smp.get(key, None)
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            x, y = v[0], v[1]
            if x is not None and y is not None and not isnan(x) and not isnan(y):
                xs.append(x); ys.append(y)

    return (safe_mean(xs), safe_mean(ys))

def pupil_from_sample(smp):
    if smp is None:
        return None
    L = smp.get("left_pupil_diameter", None)
    R = smp.get("right_pupil_diameter", None)
    return safe_mean([L, R])

def is_blink(smp):
    """
    Detecta si un sample representa un parpadeo
    Criterios: validity == 0 o pupil diameter es NaN/None
    """
    if smp is None:
        return True
    
    # Check validity fields
    left_val = smp.get('left_gaze_point_validity', 0)
    right_val = smp.get('right_gaze_point_validity', 0)
    
    # Si ambos ojos son inválidos, es un parpadeo
    if left_val == 0 and right_val == 0:
        return True
    
    # Check pupil diameter
    L = smp.get("left_pupil_diameter", None)
    R = smp.get("right_pupil_diameter", None)
    
    # Si ambas pupilas son None o NaN, es un parpadeo
    L_invalid = L is None or (isinstance(L, float) and math.isnan(L))
    R_invalid = R is None or (isinstance(R, float) and math.isnan(R))
    
    return L_invalid and R_invalid

def robust_pupil_stats(pupil_list):
    """
    Calcula estadísticas robustas de pupila excluyendo parpadeos (None)
    Retorna (median, mean, count_valid)
    """
    valid_pupils = [p for p in pupil_list if p is not None and not isnan(p)]
    
    if not valid_pupils:
        return None, None, 0
    
    import numpy as np
    median_val = float(np.median(valid_pupils))
    mean_val = float(np.mean(valid_pupils))
    
    return median_val, mean_val, len(valid_pupils)

# =========================
# VENTANA Y ESTÍMULOS
# =========================
win = visual.Window(fullscr=FULLSCR, color="black", units="height")
event.Mouse(visible=False, win=win)

# Medidas físicas en "height"
ARROW_H = 10 * MM
ARROW_W = 11 * MM
BOX_H = 22 * MM
BOX_W = 35 * MM
INNER_OFFSET = 25 * MM

box_center_x = INNER_OFFSET + (BOX_W / 2)
left_pos  = (-box_center_x, 0.0)
right_pos = ( box_center_x, 0.0)

dark_grey = [-0.4, -0.4, -0.4]

fix = visual.TextStim(win, text="+", color="white", height=0.08)

boxL = visual.Rect(win, width=BOX_W, height=BOX_H, pos=left_pos,
                   lineColor=dark_grey, fillColor=None, lineWidth=2)
boxR = visual.Rect(win, width=BOX_W, height=BOX_H, pos=right_pos,
                   lineColor=dark_grey, fillColor=None, lineWidth=2)

def draw_base():
    fix.draw()
    boxL.draw()
    boxR.draw()

def arrow_vertices_right(w=ARROW_W, h=ARROW_H):
    shaft_h = 0.30 * h
    head_w = 0.45 * w
    shaft_w = w - head_w
    xL = -w / 2
    xS = xL + shaft_w
    xR = w / 2
    yT = h / 2
    yB = -h / 2
    yST = shaft_h / 2
    ySB = -shaft_h / 2
    return [(xL, yST), (xS, yST), (xS, yT), (xR, 0.0), (xS, yB), (xS, ySB), (xL, ySB)]

arrowShape = visual.ShapeStim(
    win, vertices=arrow_vertices_right(),
    closeShape=True, fillColor="white", lineColor="white", pos=(0, 0)
)

def set_arrow(direction, pos):
    verts = arrow_vertices_right()
    if direction == "L":
        verts = [(-x, y) for (x, y) in verts]
    arrowShape.vertices = verts
    arrowShape.pos = pos

alert_tone = sound.Sound(value=500, secs=ALERT_DUR)

instr = visual.TextStim(win, text=(
    "Pulsa Z si la flecha apunta a la IZQUIERDA.\n"
    "Pulsa M si la flecha apunta a la DERECHA.\n\n"
    "Mantén la mirada en el punto de fijación.\n\n"
    "Pulsa ESPACIO para empezar.\nESC para salir."
), color="white", height=0.05)

end_txt = visual.TextStim(win, text="Fin. Gracias.\n\nPulsa ESC para salir.", color="white", height=0.06)

# AOIs (0..1 display area) derivados de la geometría real en PsychoPy
def rect_aoi_norm01(rect_stim):
    Wpx, Hpx = win.size
    x, y = rect_stim.pos
    wH = rect_stim.width
    hH = rect_stim.height

    x_px = x * (Hpx / 2.0)
    y_px = y * (Hpx / 2.0)
    w_px = wH * (Hpx / 2.0)
    h_px = hH * (Hpx / 2.0)

    xMin = x_px - w_px/2
    xMax = x_px + w_px/2
    yMin = y_px - h_px/2
    yMax = y_px + h_px/2

    # a norm01 (origen arriba izq)
    xN_min = (xMin + Wpx/2) / Wpx
    xN_max = (xMax + Wpx/2) / Wpx
    yN_min = (Hpx/2 - yMax) / Hpx
    yN_max = (Hpx/2 - yMin) / Hpx

    return (xN_min, xN_max, yN_min, yN_max)

def in_aoi(xN, yN, aoi):
    if xN is None or yN is None:
        return False
    xMin, xMax, yMin, yMax = aoi
    return (xMin <= xN <= xMax) and (yMin <= yN <= yMax)

AOI_L = rect_aoi_norm01(boxL)
AOI_R = rect_aoi_norm01(boxR)

# =========================
# TRIALS
# =========================
ALERT_LEVELS = [0, 1]
CUE_LEVELS = ["L", "R", "N"]
TLOC_LEVELS = ["L", "R"]

def make_block_trials():
    trials = []
    for alert in ALERT_LEVELS:
        for cue in CUE_LEVELS:
            for tloc in TLOC_LEVELS:
                adir = tloc  # flecha apunta hacia donde aparece
                ior_values = [0, 1] if cue in ["L", "R"] else [0]
                for ior in ior_values:
                    trials.append({"alert": alert, "cue": cue, "tloc": tloc, "adir": adir, "ior": ior})
    random.shuffle(trials)
    return trials

clock = core.Clock()

def wait_with_sampling(duration_s, baseline_list=None):
    t0 = now_psychopy()
    while now_psychopy() - t0 < duration_s:
        if USE_EYETRACKER and baseline_list is not None:
            baseline_list.append(pupil_from_sample(get_last_sample()))
        # permitir teclas de salida también durante waits
        if KEY_QUIT in event.getKeys([KEY_QUIT]):
            raise KeyboardInterrupt
        core.wait(0.002)

def run_trial(trl):
    event.clearEvents()

    pupil_baseline = []
    pupil_post = []
    dwellL = 0.0
    dwellR = 0.0
    eye_rt = None

    # BASE + jitter
    draw_base(); win.flip()
    add_marker(f"TRIAL_START alert={trl['alert']} cue={trl['cue']} tloc={trl['tloc']} ior={trl['ior']}")
    wait_with_sampling(random.uniform(FORE_MIN, FORE_MAX), baseline_list=pupil_baseline)

    # ALERTA
    if trl["alert"] == 1:
        alert_tone.play()
    wait_with_sampling(ALERT_DUR, baseline_list=pupil_baseline)
    wait_with_sampling(POST_TONE, baseline_list=pupil_baseline)

    # CUE
    if trl["cue"] == "L":
        boxL.lineColor = "white"
    elif trl["cue"] == "R":
        boxR.lineColor = "white"

    draw_base(); win.flip()
    add_marker(f"CUE_ON {trl['cue']}")
    wait_with_sampling(CUE_DUR, baseline_list=pupil_baseline)

    boxL.lineColor = dark_grey
    boxR.lineColor = dark_grey
    draw_base(); win.flip()

    wait_with_sampling(IOR_DELAY if trl["ior"] == 1 else POST_CUE, baseline_list=pupil_baseline)

    # TARGET
    target_pos = left_pos if trl["tloc"] == "L" else right_pos
    target_aoi = AOI_L if trl["tloc"] == "L" else AOI_R

    set_arrow(trl["adir"], target_pos)
    clock.reset()
    resp = rt = correct = None

    target_onset = now_psychopy()
    add_marker(f"TARGET_ON {trl['tloc']} dir={trl['adir']}")

    # target visible
    last = now_psychopy()
    while clock.getTime() < TARGET_DUR:
        draw_base(); arrowShape.draw(); win.flip()

        nowt = now_psychopy()
        dt = nowt - last
        last = nowt

        # eyetracking online (solo métricas rápidas; lo serio se hace offline)
        if USE_EYETRACKER:
            smp = get_last_sample()
            xN, yN = gaze_norm01_from_sample(smp)
            pupil_post.append(pupil_from_sample(smp))

            if in_aoi(xN, yN, AOI_L):
                dwellL += dt
            elif in_aoi(xN, yN, AOI_R):
                dwellR += dt

            if eye_rt is None and in_aoi(xN, yN, target_aoi):
                eye_rt = now_psychopy() - target_onset

        keys = event.getKeys([KEY_LEFT, KEY_RIGHT, KEY_QUIT], timeStamped=clock)
        if keys:
            k, t = keys[0]
            if k == KEY_QUIT:
                raise KeyboardInterrupt
            resp, rt = k, t

    # ventana de respuesta
    last = now_psychopy()
    while clock.getTime() < RESP_TIMEOUT and resp is None:
        draw_base(); win.flip()

        nowt = now_psychopy()
        dt = nowt - last
        last = nowt

        if USE_EYETRACKER:
            smp = get_last_sample()
            xN, yN = gaze_norm01_from_sample(smp)
            pupil_post.append(pupil_from_sample(smp))

            if in_aoi(xN, yN, AOI_L):
                dwellL += dt
            elif in_aoi(xN, yN, AOI_R):
                dwellR += dt

            if eye_rt is None and in_aoi(xN, yN, target_aoi):
                eye_rt = now_psychopy() - target_onset

        keys = event.getKeys([KEY_LEFT, KEY_RIGHT, KEY_QUIT], timeStamped=clock)
        if keys:
            k, t = keys[0]
            if k == KEY_QUIT:
                raise KeyboardInterrupt
            resp, rt = k, t

    if resp:
        correct = ((resp == KEY_LEFT and trl["adir"] == "L") or
                   (resp == KEY_RIGHT and trl["adir"] == "R"))

    add_marker("TRIAL_END")

    # An\u00e1lisis pupilar robusto 
    base_median, base_mean, base_valid = robust_pupil_stats(pupil_baseline)
    post_median, post_mean, post_valid = robust_pupil_stats(pupil_post)
    
    # Contar parpadeos
    blink_count_baseline = sum(1 for p in pupil_baseline if p is None)
    blink_count_post = sum(1 for p in pupil_post if p is None)
    
    # Delta usando mediana (m\u00e1s robusto)
    pupil_delta_median = (post_median - base_median) if (base_median is not None and post_median is not None) else None
    pupil_delta_mean = (post_mean - base_mean) if (base_mean is not None and post_mean is not None) else None

    return (resp, rt, correct, eye_rt, dwellL, dwellR, 
            base_median, base_mean, base_valid,
            post_median, post_mean, post_valid,
            pupil_delta_median, pupil_delta_mean,
            blink_count_baseline, blink_count_post)

# =========================
# EXP HANDLER
# =========================
# Nombre de archivo con "_results" antes de la extensión
exp = data.ExperimentHandler(dataFileName=f"posner_{participant_id}_{timestamp}_results")
exp.addData("participant_id", participant_id)
exp.addData("date", data.getDateStr())
exp.addData("monitor_width_cm", monitor_width_cm)
exp.addData("monitor_height_cm", monitor_height_cm)

# =========================
# PROGRAMA PRINCIPAL (TRY/FINALLY PARA GUARDAR SIEMPRE)
# =========================
try:
    # Conectar Tobii
    if USE_EYETRACKER:
        ok, msg = start_tobii()
        print("TOBII:", msg)
        if not ok:
            USE_EYETRACKER = False
            print("Continuaré SIN eyetracking.")

    # Calibración con validación de calidad
    if USE_EYETRACKER:
        calibration_success = False
        calibration_attempts = 0
        max_attempts = 5
        
        while not calibration_success and calibration_attempts < max_attempts:
            calibration_attempts += 1
            print(f"\n{'='*60}")
            print(f"INTENTO DE CALIBRACIÓN {calibration_attempts}/{max_attempts}")
            print(f"{'='*60}")
            
            try:
                success, cal_stats = tobii_calibration.run_calibration(
                    win, ET, participant_id, monitor_width_cm, 
                    win.size[0]  # monitor width in pixels
                )
                
                if success:
                    calibration_success = True
                    print("\n✓ Calibración exitosa, continuando con el experimento...")
                    # Guardar distancia de viewing en exp
                    viewing_dist = cal_stats.get('viewing_distance', {})
                    exp.addData("viewing_distance_cm", viewing_dist.get('mean_cm', None))
                    exp.addData("viewing_distance_std_cm", viewing_dist.get('std_cm', None))
                else:
                    print("\n✗ Calibración fallida, reintentando...")
                    core.wait(1.0)
                    
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"Error durante calibración: {e}")
                traceback.print_exc()
                core.wait(1.0)
        
        if not calibration_success:
            print(f"\n{'='*60}")
            print("ERROR: No se pudo lograr una calibración aceptable")
            print(f"después de {max_attempts} intentos.")
            print("='*60}")
            raise RuntimeError("Calibración fallida")


    # Instrucciones + arranque robusto (sin waitKeys)
    instr.draw()
    win.flip()
    print("Esperando tecla SPACE para comenzar...")

    while True:
        keys = event.getKeys()
        if "space" in keys:
            print("SPACE detectado, empezando experimento")
            break
        if KEY_QUIT in keys:
            raise KeyboardInterrupt
        core.wait(0.01)

    # PRÁCTICA
    for pb in range(1, N_PRACTICE_BLOCKS + 1):
        trials = make_block_trials()
        for i, trl in enumerate(trials, start=1):
            (resp, rt, correct, eye_rt, dwellL, dwellR,
             base_median, base_mean, base_valid,
             post_median, post_mean, post_valid,
             pupil_delta_median, pupil_delta_mean,
             blink_count_baseline, blink_count_post) = run_trial(trl)

            exp.addData("phase", "practice")
            exp.addData("block", pb)
            exp.addData("trial_in_block", i)
            for key in trl:
                exp.addData(key, trl[key])

            exp.addData("resp", resp)
            exp.addData("rt", rt)
            exp.addData("correct", correct)

            exp.addData("eye_rt_to_targetAOI", eye_rt)
            exp.addData("dwell_leftAOI_s", dwellL)
            exp.addData("dwell_rightAOI_s", dwellR)
            
            # Métricas pupilares robustas
            exp.addData("pupil_baseline_median", base_median)
            exp.addData("pupil_baseline_mean", base_mean)
            exp.addData("pupil_baseline_valid_samples", base_valid)
            exp.addData("pupil_post_median", post_median)
            exp.addData("pupil_post_mean", post_mean)
            exp.addData("pupil_post_valid_samples", post_valid)
            exp.addData("pupil_delta_median", pupil_delta_median)
            exp.addData("pupil_delta_mean", pupil_delta_mean)
            exp.addData("blink_count_baseline", blink_count_baseline)
            exp.addData("blink_count_post", blink_count_post)

            exp.nextEntry()

        win.color = "black"
        win.flip()
        core.wait(ITI_BLACK)

    # EXPERIMENTAL
    for b in range(1, N_EXP_BLOCKS + 1):
        trials = make_block_trials()
        for i, trl in enumerate(trials, start=1):
            (resp, rt, correct, eye_rt, dwellL, dwellR,
             base_median, base_mean, base_valid,
             post_median, post_mean, post_valid,
             pupil_delta_median, pupil_delta_mean,
             blink_count_baseline, blink_count_post) = run_trial(trl)

            exp.addData("phase", "exp")
            exp.addData("block", b)
            exp.addData("trial_in_block", i)
            for key in trl:
                exp.addData(key, trl[key])

            exp.addData("resp", resp)
            exp.addData("rt", rt)
            exp.addData("correct", correct)

            exp.addData("eye_rt_to_targetAOI", eye_rt)
            exp.addData("dwell_leftAOI_s", dwellL)
            exp.addData("dwell_rightAOI_s", dwellR)
            
            # Métricas pupilares robustas
            exp.addData("pupil_baseline_median", base_median)
            exp.addData("pupil_baseline_mean", base_mean)
            exp.addData("pupil_baseline_valid_samples", base_valid)
            exp.addData("pupil_post_median", post_median)
            exp.addData("pupil_post_mean", post_mean)
            exp.addData("pupil_post_valid_samples", post_valid)
            exp.addData("pupil_delta_median", pupil_delta_median)
            exp.addData("pupil_delta_mean", pupil_delta_mean)
            exp.addData("blink_count_baseline", blink_count_baseline)
            exp.addData("blink_count_post", blink_count_post)

            exp.nextEntry()

        win.color = "black"
        win.flip()
        core.wait(ITI_BLOCK)

    # Fin (pantalla)
    end_txt.draw()
    win.flip()
    event.waitKeys(keyList=[KEY_QUIT])

except KeyboardInterrupt:
    print("Salida solicitada (ESC). Guardando datos...")

except Exception as e:
    print("ERROR inesperado. Guardando datos y cerrando...")
    traceback.print_exc()

finally:
    # Parar Tobii
    stop_tobii()

    # Guardar conducta
    try:
        exp.saveAsWideText(exp.dataFileName + ".csv")
        print("Guardado:", exp.dataFileName + ".csv")
    except Exception:
        print("No pude guardar CSV conductual.")
        traceback.print_exc()

    # Guardar gaze samples crudos
    try:
        out_gaze = exp.dataFileName + "_gaze_samples.csv"
        if gaze_samples:
            fieldnames = sorted(gaze_samples[0].keys())
            with open(out_gaze, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                for row in gaze_samples:
                    w.writerow(row)
            print("Guardado:", out_gaze)
        else:
            # crea archivo vacío con aviso
            with open(out_gaze, "w", newline="", encoding="utf-8") as f:
                f.write("NO_SAMPLES\n")
            print("Aviso: no hubo samples. Creado:", out_gaze)
    except Exception:
        print("No pude guardar gaze samples.")
        traceback.print_exc()

    # Guardar markers
    try:
        out_mark = exp.dataFileName + "_markers.csv"
        with open(out_mark, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["psychopy_time_s", "tobii_system_time_us", "message"])
            for record in markers:
                if len(record) == 3:
                    psy_time, tobii_time, msg = record
                    w.writerow([psy_time, tobii_time if tobii_time else "", msg])
                else:  # Fallback para compatibilidad
                    psy_time, msg = record[0], record[-1]
                    w.writerow([psy_time, "", msg])
        print("Guardado:", out_mark)
    except Exception:
        print("No pude guardar markers.")
        traceback.print_exc()

    # Cerrar ventana
    try:
        win.close()
    except Exception:
        pass
    core.quit()
