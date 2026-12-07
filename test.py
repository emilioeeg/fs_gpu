import os
import cv2
import json
import time
import shutil
import hashlib
import argparse
import numpy as np
import glob
from tqdm import tqdm
import gradio as gr
import datetime

# ------------------------------ MOCKS & CONFIGS ------------------------------

# Global configs idénticas a app.py
CROP_MAP = {
    "t": (20, 100), "b": (21, 400), "l": (22, 100), "r": (23, 400)
}
CONDITION_MAP = {
    '0': 'All Female', '1': 'All Male', 
    'l': 'Left Most', 'r': 'Right Most', 'u': 'Top Most', 'd': 'Bottom Most', 
    'm': 'Middle', 'b': 'Biggest', 's': 'Smallest'
}

# Simulación de objetos de InsightFace
class MockFace:
    def __init__(self, **kwargs):
        self.bbox = np.array([10, 10, 50, 50])
        self.kps = np.array([[10,10], [20,10], [15,15], [12,20], [18,20]])
        self.det_score = 0.99
        self.embedding = np.random.rand(512) # Fake embedding
        self.gender = 1
        self.sex = 'M'
        self.age = 30
        self.__dict__.update(kwargs)

class MockAnalyser:
    def get(self, img):
        # Simula detectar 1 cara siempre
        return [MockFace()]

class MockSwapper:
    def batch_forward(self, frame_paths, targets, sources):
        # Simula el procesamiento pero retorna colores
        # Retorna (preds, matrs)
        preds = []
        matrs = []
        for i, path in enumerate(frame_paths):
            # En la vida real, swapper devuelve la cara 512x512
            # Aquí devolvemos un cuadro de color sólido basado en el source
            # Para simular, leemos el source (que vendría en sources[i])
            # Como es un mock complejo, simplificamos: devolvemos azul
            fake_swap = np.zeros((512, 512, 3), dtype=np.uint8)
            fake_swap[:] = (255, 0, 0) # Azul por defecto
            
            # Matriz de transformación identidad simulada
            fake_mat = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            
            preds.append(fake_swap)
            matrs.append(fake_mat)
        return preds, matrs

# Inicializar Mocks Globales
FACE_ANALYSER = MockAnalyser()
FACE_SWAPPER = MockSwapper()

# ------------------------------ HELPERS (COPIED FROM APP.PY) ------------------------------

def generate_job_id(video_basename, source_data, settings):
    if isinstance(source_data, tuple) and len(source_data) == 2:
        src_path = source_data[0]
        src_name = os.path.splitext(os.path.basename(src_path))[0] if src_path else "Unknown"
    else:
        src_name = "Specific_Face"
    config_str = f"{settings[0]}_{settings[5]}_{settings[10]}"
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:6]
    return f"{video_basename}_{src_name}_{config_hash}"

def parse_override_config(config_str, current_settings, current_source_data, src_root_dir):
    if not config_str: return current_settings, current_source_data
    new_settings = list(current_settings)
    ct, cb, cl, cr = 0, 511, 0, 511
    
    new_cond = new_settings[0]
    model_start = 0
    if len(config_str) > 0:
        char = config_str[0].lower()
        if char in CONDITION_MAP:
            new_cond = CONDITION_MAP[char]
            model_start = 1
    if len(config_str) > 1:
        char = config_str[1].lower()
        if char in CROP_MAP:
            val = CROP_MAP[char][1]
            if char == 't': ct = val
            elif char == 'b': cb = val
            elif char == 'l': cl = val
            elif char == 'r': cr = val
            model_start = 2
    
    model_name = config_str[model_start:]
    new_settings[0] = new_cond
    new_settings[10] = (ct, cb, cl, cr)
    
    # En sandbox no buscamos el modelo real, solo imprimimos
    if model_name:
        print(f"   -> [Sandbox] Requesting Model Override: {model_name}")
        
    return tuple(new_settings), current_source_data

def parse_batch_string(batch_str):
    indices = set()
    if not batch_str: return []
    parts = str(batch_str).split(',')
    for part in parts:
        part = part.strip()
        if '-' in part:
            try:
                start, end = map(int, part.split('-'))
                for i in range(start-1, end): indices.add(i)
            except: pass
        else:
            try:
                val = int(part)
                indices.add(val - 1) 
            except: pass
    return sorted(list(indices))

def load_overrides(output_dir, job_name):
    path = os.path.join(output_dir, "overrides.json")
    if not os.path.exists(path): return None
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        if job_name in data:
            job_data = data[job_name]
            return {
                "active": True,
                "batches": parse_batch_string(job_data.get("batches", "")),
                "config": job_data.get("config", ""),
                "force": True
            }
    except Exception as e:
        print(f"⚠️ Error reading overrides: {e}")
    return None

def get_face_hash(target_embedding, source_name, enhancer_name):
    emb_str = str(target_embedding[:20]) 
    key = f"{emb_str}_{source_name}_{enhancer_name}"
    return hashlib.md5(key.encode()).hexdigest()

def settings_to_dict(settings):
    (condition, detect_condition, detect_size, detect_thresh, face_scale, 
     face_enhancer_name, enable_face_parser, mask_includes, mask_soft_iterations,
     enable_laplacian_blend, crop_mask, blur_amount, erode_amount) = settings
    return {
        "Condition": condition,
        "Enhancer": face_enhancer_name,
        "Crop": crop_mask,
        "Mask": f"B:{blur_amount}/E:{erode_amount}"
    }

def log_json(title, data):
    print(f"\n╔════ {title.upper()} ════╗")
    print(json.dumps(data, indent=4, default=str))
    print(f"╚════{'═'*len(title)}════╝\n")

# ------------------------------ MANAGERS ------------------------------

class JobManager:
    def __init__(self, output_dir):
        self.db_path = os.path.join(output_dir, "job_history.json")
        self.output_dir = output_dir
        self.ensure_db()

    def ensure_db(self):
        if not os.path.exists(self.output_dir): os.makedirs(self.output_dir, exist_ok=True)
        if not os.path.exists(self.db_path):
            with open(self.db_path, 'w') as f: json.dump({}, f)

    def load_jobs(self):
        try:
            with open(self.db_path, 'r') as f: return json.load(f)
        except: return {}

    def save_jobs(self, jobs):
        with open(self.db_path, 'w') as f: json.dump(jobs, f, indent=4)

    def create_job(self, job_id, total_frames, batch_size, user_output_name=""):
        jobs = self.load_jobs()
        if job_id not in jobs:
            job_temp_path = os.path.join(self.output_dir, "_jobs", job_id, "temp")
            jobs[job_id] = {
                "status": "PENDING",
                "user_name_ref": user_output_name,
                "total_frames": total_frames,
                "batch_size": batch_size,
                "processed_batches": [],
                "last_update": str(datetime.datetime.now()),
                "temp_dir": job_temp_path 
            }
            self.save_jobs(jobs)
        else:
            jobs[job_id]["user_name_ref"] = user_output_name
            self.save_jobs(jobs)
        return job_id

    def update_batch_complete(self, job_id, batch_index):
        jobs = self.load_jobs()
        if job_id in jobs:
            if batch_index not in jobs[job_id]["processed_batches"]:
                jobs[job_id]["processed_batches"].append(batch_index)
            jobs[job_id]["last_update"] = str(datetime.datetime.now())
            jobs[job_id]["status"] = "PROCESSING"
            self.save_jobs(jobs)

    def complete_job(self, job_id):
        jobs = self.load_jobs()
        if job_id in jobs:
            jobs[job_id]["status"] = "COMPLETED"
            self.save_jobs(jobs)
            
    def get_job_status(self, job_id):
        return self.load_jobs().get(job_id, None)

class SimpleFace:
    def __init__(self, **kwargs): self.__dict__.update(kwargs)

class FaceSerializer:
    @staticmethod
    def to_dict(face):
        return {
            "bbox": face.bbox.tolist(), "kps": face.kps.tolist(),
            "det_score": float(face.det_score), "embedding": face.embedding.tolist(),
            "gender": 1, "sex": "M", "age": 25
        }
    @staticmethod
    def from_dict(data):
        return SimpleFace(
            bbox=np.array(data["bbox"]), kps=np.array(data["kps"]),
            det_score=data["det_score"], embedding=np.array(data["embedding"]),
            gender=data.get("gender", 1), sex=data.get("sex", "M"), age=data.get("age", 25)
        )

# ------------------------------ CACHE WORKERS (MOCKED) ------------------------------

def get_cached_analysis(frame_paths, analyser, cache_dir):
    # Simula la lectura/escritura de JSONs de análisis
    if not os.path.exists(cache_dir): os.makedirs(cache_dir, exist_ok=True)
    results = []
    for path in frame_paths:
        base_name = os.path.basename(path)
        json_name = os.path.splitext(base_name)[0] + ".json"
        json_path = os.path.join(cache_dir, json_name)
        
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    results.append([FaceSerializer.from_dict(d) for d in data])
            except: pass
        else:
            # Create Dummy Face
            face = MockFace()
            faces = [face]
            results.append(faces)
            # Save Dummy Cache
            try:
                faces_data = [FaceSerializer.to_dict(f) for f in faces]
                with open(json_path, 'w') as f: json.dump(faces_data, f)
            except: pass
    return results

def paste_to_whole_mock(frame_path, color_rgb, crop_mask):
    """
    Simula el 'paste_to_whole' pintando el frame del color del source.
    Si hay crop_mask, dibuja un recuadro.
    """
    img = cv2.imread(frame_path)
    if img is None: return
    
    # 1. Pinta todo del color del source (Simula Swap)
    # OpenCV usa BGR, gradio pasa RGB normalmente? Asumamos BGR para cv2
    img[:] = color_rgb[::-1] 
    
    # 2. Dibuja Crop Mask si no es default (Simula Override Settings)
    t, b, l, r = crop_mask
    if t != 0 or b != 511 or l != 0 or r != 511:
        # Dibujar rectangulo blanco para mostrar que el crop settings llegó
        cv2.rectangle(img, (10, 10), (img.shape[1]-10, img.shape[0]-10), (255, 255, 255), 5)
        cv2.putText(img, f"CROP: T{t} B{b}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.imwrite(frame_path, img)

def process_frames_chunk(chunk_paths, source_data, settings, base_cache_dir):
    """
    MOCKED WORKER:
    - Analiza (simulado JSON)
    - Revisa Swap Cache (simulado archivos)
    - Genera 'Swap' (Pinta color)
    """
    # Stats
    stats = {"frames": len(chunk_paths), "cache_hits": 0, "gpu_generations": 0}
    
    # Cache setup
    job_folder = os.path.dirname(base_cache_dir)
    swap_cache_dir = os.path.join(job_folder, "swap_cache")
    os.makedirs(swap_cache_dir, exist_ok=True)
    
    # Settings
    (condition, _, _, _, _, face_enhancer_name, _, _, _, _, crop_mask, _, _) = settings
    
    # 1. Analysis
    raw_faces_list = get_cached_analysis(chunk_paths, FACE_ANALYSER, base_cache_dir)
    
    # 2. Source Color (Simulation)
    source_path = source_data[0]
    source_name = os.path.splitext(os.path.basename(source_path))[0]
    
    # Leemos el source para sacar su color promedio
    s_img = cv2.imread(source_path)
    avg_color = s_img.mean(axis=0).mean(axis=0) # BGR
    avg_color_rgb = (int(avg_color[2]), int(avg_color[1]), int(avg_color[0]))

    # 3. Swap Loop
    for i, frame_path in enumerate(chunk_paths):
        # Simular Target (siempre el primero)
        target = raw_faces_list[i][0]
        
        # Check Cache
        face_hash = get_face_hash(target.embedding, source_name, face_enhancer_name)
        cache_path = os.path.join(swap_cache_dir, f"{face_hash}.txt") # Usamos txt para mockear rapido
        
        if os.path.exists(cache_path):
            stats["cache_hits"] += 1
            # Simular carga: no hacemos nada, ya 'tenemos' la imagen mentalmente
        else:
            stats["gpu_generations"] += 1
            # Simular guardado
            with open(cache_path, 'w') as f: f.write("cached")
            time.sleep(0.1) # Simular tiempo de GPU
            
        # 4. Paste Back (La parte visual)
        paste_to_whole_mock(frame_path, avg_color_rgb, crop_mask)

    print(f"   [Stats] Frames: {stats['frames']} | 💾 Cached: {stats['cache_hits']} | ⚡ GPU: {stats['gpu_generations']}")
    return True

# ------------------------------ MAIN PROCESS LOGIC ------------------------------

def process(video_path, source_path, output_path, output_name, delete_temp, *settings_args):
    """
    Simulates the Main Video Pipeline from app.py
    """
    
    # 0. Pack settings tuple
    # Mapeamos args de Gradio a la tupla interna
    # (cond, det_cond, det_size, det_thresh, scale, enhancer, parser, incl, soft, laplacian, crop, blur, erode)
    # Asumimos que *settings_args trae esto en orden.
    settings = tuple(settings_args)
    
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    print(f"--- Sandbox Video Mode: {video_basename} ---")
    
    # 1. CENTRAL CACHE
    cache_root = os.path.join(output_path, "_CACHE", video_basename)
    frames_cache_dir = os.path.join(cache_root, "frames")
    analysis_cache_dir = os.path.join(cache_root, "analysis")
    os.makedirs(frames_cache_dir, exist_ok=True)
    os.makedirs(analysis_cache_dir, exist_ok=True)
    
    # 2. EXTRACT FRAMES
    image_sequence = glob.glob(os.path.join(frames_cache_dir, "frame_*.jpg"))
    if not image_sequence:
        print("⏳ Extracting frames...")
        cap = cv2.VideoCapture(video_path)
        i = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            p = os.path.join(frames_cache_dir, f"frame_{i}.jpg")
            cv2.imwrite(p, frame)
            image_sequence.append(p)
            i += 1
        cap.release()
    
    # Sort
    try: image_sequence.sort(key=lambda f: int(os.path.basename(f).split('_')[1].split('.')[0]))
    except: pass
    
    # 3. JOB SETUP
    source_data = (source_path, 25)
    job_id = generate_job_id(video_basename, source_data, settings)
    
    # Log Start
    log_json("NEW JOB STARTED", {
        "Video": video_basename, "Job ID": job_id, "Output": output_name,
        "Settings": settings_to_dict(settings)
    })
    
    job_mgr = JobManager(output_path)
    # FORZAMOS BATCH SIZE = 1 para ver el progreso frame a frame en el sandbox
    chunk_limit = 1 
    job_mgr.create_job(job_id, len(image_sequence), chunk_limit, user_output_name=output_name)
    
    # 4. JOB TEMP
    job_temp_dir = os.path.join(output_path, output_name, "temp")
    if os.path.exists(job_temp_dir): shutil.rmtree(job_temp_dir)
    os.makedirs(job_temp_dir, exist_ok=True)
    
    # 5. LOOP
    status_now = job_mgr.get_job_status(job_id)
    chunks = [image_sequence[i:i + chunk_limit] for i in range(0, len(image_sequence), chunk_limit)]
    
    override_conf = load_overrides(output_path, output_name)
    if override_conf: print(f"⚙️ OVERRIDE ACTIVE: {override_conf}")
    
    for i, source_chunk_paths in tqdm(enumerate(chunks), total=len(chunks)):
        is_done = i in status_now["processed_batches"]
        should_run = False
        
        curr_settings = settings
        curr_source = source_data
        
        if override_conf and i in override_conf["batches"]:
            should_run = True
            curr_settings, curr_source = parse_override_config(
                override_conf['config'], settings, source_data, os.path.dirname(source_path)
            )
            log_json(f"⚡ BATCH {i+1} OVERRIDE", {"Config": override_conf['config'], "NewSettings": settings_to_dict(curr_settings)})
        elif not is_done:
            should_run = True
            
        if not should_run: continue
        
        # Copy to Job Temp
        job_chunk_paths = []
        for p in source_chunk_paths:
            dst = os.path.join(job_temp_dir, os.path.basename(p))
            shutil.copy2(p, dst)
            job_chunk_paths.append(dst)
            
        # Process
        yield f"Processing Batch {i+1}...", None
        process_frames_chunk(job_chunk_paths, curr_source, curr_settings, analysis_cache_dir)
        
        job_mgr.update_batch_complete(job_id, i)
        
        # Preview
        preview_img = cv2.imread(job_chunk_paths[-1])[:,:,::-1]
        yield f"Batch {i+1} Done", preview_img
        
    # 6. MERGE (Simulated with FFMPEG command print)
    final_frames = glob.glob(os.path.join(job_temp_dir, "frame_*.jpg"))
    # Simple Video Writer
    out_vid = os.path.join(output_path, output_name + ".mp4")
    h, w, _ = cv2.imread(final_frames[0]).shape
    writer = cv2.VideoWriter(out_vid, cv2.VideoWriter_fourcc(*'mp4v'), 1, (w, h))
    for f in final_frames:
        writer.write(cv2.imread(f))
    writer.release()
    
    if delete_temp and not override_conf:
        shutil.rmtree(job_temp_dir)
        
    yield f"Completed! Saved to {out_vid}", None


# ------------------------------ SETUP TEST FILES ------------------------------

def setup_files():
    if not os.path.exists("sandbox_video.mp4"):
        # Crear video negro 5 frames
        writer = cv2.VideoWriter("sandbox_video.mp4", cv2.VideoWriter_fourcc(*'mp4v'), 1, (512, 512))
        black = np.zeros((512, 512, 3), dtype=np.uint8)
        for _ in range(5): writer.write(black)
        writer.release()
        print("✅ Created sandbox_video.mp4")
        
    if not os.path.exists("sandbox_source.png"):
        # Crear source ROJO
        red = np.zeros((512, 512, 3), dtype=np.uint8)
        red[:] = (0, 0, 255) # BGR
        cv2.imwrite("sandbox_source.png", red)
        print("✅ Created sandbox_source.png")

# ------------------------------ GRADIO UI ------------------------------

setup_files()

with gr.Blocks() as interface:
    gr.Markdown("# FS Sandbox Environment")
    gr.Markdown("Tests: Job Manager, Central Cache, Overrides, Resume. \n*Video is forced to 1 fps, 1 frame per batch.*")
    
    with gr.Row():
        with gr.Column():
            vid_input = gr.Video(value="sandbox_video.mp4", label="Test Video")
            src_input = gr.Image(value="sandbox_source.png", type="filepath", label="Source (Color controls output)")
            
            out_dir = gr.Textbox(value="sandbox_out", label="Output Dir")
            out_name = gr.Textbox(value="Result1", label="Job Name")
            
            # Settings Mocks
            with gr.Accordion("Settings", open=True):
                s_cond = gr.Dropdown(["All Face"], value="All Face", label="Condition")
                s_enhancer = gr.Dropdown(["NONE", "GFPGAN"], value="NONE", label="Enhancer")
                # Crop Mask Tuple (T, B, L, R)
                s_crop_t = gr.Slider(0, 511, 0, label="Crop Top")
                s_crop_b = gr.Slider(0, 511, 511, label="Crop Bottom")
                
                # Hidden args filler
                s_del_temp = gr.Checkbox(False, label="Delete Job Temp")
                
            btn = gr.Button("Run Sandbox Swap", variant="primary")
            
        with gr.Column():
            status = gr.Textbox(label="Status")
            preview = gr.Image(label="Last Processed Frame")
    
    def run_wrapper(vid, src, odir, oname, del_temp, cond, enh, ct, cb):
        # Construct full settings tuple matching app.py signature
        # indices: 0=cond, 5=enh, 10=crop(t,b,l,r)
        
        # Defaults for unused
        crop = (ct, cb, 0, 511)
        
        args = (
            cond, "best", 640, 0.6, 1.0, 
            enh, False, [], 10, 
            True, crop, 0.1, 0.1
        )
        
        runner = process(vid, src, odir, oname, del_temp, *args)
        for update in runner:
            yield update

    btn.click(fn=run_wrapper, 
              inputs=[vid_input, src_input, out_dir, out_name, s_del_temp, s_cond, s_enhancer, s_crop_t, s_crop_b],
              outputs=[status, preview])

if __name__ == "__main__":
    interface.launch()