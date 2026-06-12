import os
import glob
import shutil

BASE_DIR = '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner'
RAW_DIR = os.path.join(BASE_DIR, '00.data/00.raw')
CLEAN_DIR = os.path.join(RAW_DIR, 'clean_subjects')

def get_id_from_filename(filename):
    """Extract ID from posner_XXXX_* or calibration_XXXX.*"""
    basename = os.path.basename(filename)
    extracted_id = None
    
    if basename.startswith('posner_'):
        parts = basename.split('_')
        if len(parts) > 1:
            extracted_id = parts[1]
    elif basename.startswith('calibration_'):
        parts = basename.split('_')
        if len(parts) > 1:
            extracted_id = parts[1].split('.')[0]
            
    if extracted_id:
        extracted_id = ''.join(e for e in str(extracted_id).upper() if e.isalnum())
        return extracted_id
    return None

def main():
    print("=== SCRIPT 00: ORGANIZADOR DE RAW DATA ===")
    print("Iniciando copia segura de archivos...")
    
    if not os.path.exists(CLEAN_DIR):
        os.makedirs(CLEAN_DIR)
        
    # Get all files in raw directories (excluding clean_subjects itself)
    all_files = glob.glob(os.path.join(RAW_DIR, '**', '*'), recursive=True)
    files_to_process = [f for f in all_files if os.path.isfile(f) and 'clean_subjects' not in f and 'legacy_disordered' not in f]
    
    print(f"Encontrados {len(files_to_process)} archivos brutos en las carpetas originales.")
    
    copied_count = 0
    subjects = set()
    
    for fpath in files_to_process:
        # Ignore hidden files
        if os.path.basename(fpath).startswith('.'):
            continue
            
        subj_id = get_id_from_filename(fpath)
        if not subj_id:
            continue
            
        subjects.add(subj_id)
        
        # Create target directory
        target_dir = os.path.join(CLEAN_DIR, subj_id)
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)
            
        target_path = os.path.join(target_dir, os.path.basename(fpath))
        
        # Copy file if it doesn't exist
        if not os.path.exists(target_path):
            shutil.copy2(fpath, target_path)
            copied_count += 1
            
    print(f"\n✅ Proceso Finalizado con éxito.")
    print(f"   -> Sujetos únicos organizados: {len(subjects)}")
    print(f"   -> Archivos totales copiados: {copied_count}")
    print(f"   -> Nueva ruta limpia: {CLEAN_DIR}")

if __name__ == '__main__':
    main()
