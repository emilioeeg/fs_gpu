import datetime
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏁 ----- START -----")
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING os, itertools, cv2, glob, time, shutil, argparse, platform, datetime, subprocess, numpy, threading, queue, tdqm, concurrent, json, pickle, hashlib -----")
import os
import itertools
import cv2
import glob
import time
import shutil
import argparse
import platform
import subprocess
import numpy as np
import threading
import queue
from tqdm import tqdm
import concurrent.futures
import json
import pickle
import hashlib
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING gradio -----")
import gradio as gr
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING moviepy -----")
from moviepy.editor import VideoFileClip
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING utils -----")
from utils import trim_video, StreamerThread, ProcessBar, open_directory, split_list_by_lengths, merge_img_sequence_from_ref, create_image_grid
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING torch -----")
import torch
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING insightface -----")
import insightface
from insightface.app.common import Face
# GPU-ENABLED: Uncomment out this line to use GPU:
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING onnxruntime(gpu only) -----")
import onnxruntime
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING face_swapper, face_analyser, face_parsing, face_enhancer, analyse_face -----")
from face_swapper import Inswapper, paste_to_whole
from face_analyser import detect_conditions, get_analysed_data, swap_options_list, analyse_face
from face_parsing import init_parsing_model, get_parsed_mask, mask_regions, mask_regions_to_list
from face_enhancer import get_available_enhancer_names, load_face_enhancer_model, cv2_interpolations

print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📚 Imports finished. Initializing settings...")

# ------------------------------ GLOBAL CONFIGS ------------------------------
CROP_MAP = {
    "t": (20, 100), "b": (21, 400), "l": (22, 100), "r": (23, 400)
}
CONDITION_MAP = {
    '0': 'All Female', '1': 'All Male', 
    'l': 'Left Most', 'r': 'Right Most', 'u': 'Top Most', 'd': 'Bottom Most', 
    'm': 'Middle', 'b': 'Biggest', 's': 'Smallest'
}
## ------------------------------ USER ARGS ------------------------------

parser = argparse.ArgumentParser(description="Free Face Swapper")
parser.add_argument("--res", help="Default Output directory", default=os.getcwd())
parser.add_argument("--src", help="Default Source directory", default=os.getcwd())
parser.add_argument("--batch_size", help="Gpu batch size", default=32)
# GPU-ENABLED: Uncomment out this line to use GPU:
parser.add_argument("--cuda", action="store_true", help="Enable cuda", default=True)
parser.add_argument(
    "--colab", action="store_true", help="Enable colab mode", default=False
)
user_args = parser.parse_args()

## ------------------------------ DEFAULTS ------------------------------

USE_COLAB = user_args.colab
# GPU-ENABLED: Set value to -> user_args.cuda
USE_CUDA = user_args.cuda
DEF_OUTPUT_PATH = r"W:\My Drive\hk" if user_args.res == "r" else user_args.res
DEF_SRC_PATH = r"W:\My Drive\hk" if user_args.src == "r" else user_args.src
BATCH_SIZE = int(user_args.batch_size)
WORKSPACE = None
OUTPUT_FILE = None
CURRENT_FRAME = None
STREAMER = None
DETECT_CONDITION = "best detection"
DETECT_SIZE = 640
DETECT_THRESH = 0.6
NUM_OF_SRC_SPECIFIC = 10
MASK_INCLUDE = [
    "Skin",
    "R-Eyebrow",
    "L-Eyebrow",
    "L-Eye",
    "R-Eye",
    "Nose",
    "Mouth",
    "L-Lip",
    "U-Lip"
]
MASK_SOFT_KERNEL = 17
MASK_SOFT_ITERATIONS = 10
MASK_BLUR_AMOUNT = 0.1
MASK_ERODE_AMOUNT = 0.15

FACE_SWAPPER = None
FACE_ANALYSER = None
FACE_ENHANCER = None
FACE_PARSER = None

print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 🔍 Scanning for Face Enhancer models...")
FACE_ENHANCER_LIST = ["NONE"]
FACE_ENHANCER_LIST.extend(get_available_enhancer_names())
FACE_ENHANCER_LIST.extend(cv2_interpolations)
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ✅ Found {len(FACE_ENHANCER_LIST)} enhancers.")

## ------------------------------ SET EXECUTION PROVIDER ------------------------------
# Note: Non CUDA users may change settings here

PROVIDER = ["CPUExecutionProvider"]

if USE_CUDA:
    available_providers = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" in available_providers:
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}]\n********** Running on CUDA **********\n")
        PROVIDER = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        USE_CUDA = False
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}]\n********** CUDA unavailable running on CPU **********\n")
else:
    USE_CUDA = False
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}]\n********** Running on CPU **********\n")

device = "cuda" if USE_CUDA else "cpu"
EMPTY_CACHE = lambda: torch.cuda.empty_cache() if device == "cuda" else None

## ------------------------------ LOAD MODELS ------------------------------

def load_face_analyser_model(name="buffalo_l"):
    global FACE_ANALYSER
    if FACE_ANALYSER is None:
        FACE_ANALYSER = insightface.app.FaceAnalysis(name=name, providers=PROVIDER)
        FACE_ANALYSER.prepare(
            ctx_id=0, det_size=(DETECT_SIZE, DETECT_SIZE), det_thresh=DETECT_THRESH
        )


def load_face_swapper_model(path="./assets/pretrained_models/inswapper_128.onnx"):
    global FACE_SWAPPER
    if FACE_SWAPPER is None:
        batch = int(BATCH_SIZE) if device == "cuda" else 1
        FACE_SWAPPER = Inswapper(model_file=path, batch_size=batch, providers=PROVIDER)


def load_face_parser_model(path="./assets/pretrained_models/79999_iter.pth"):
    global FACE_PARSER
    if FACE_PARSER is None:
        FACE_PARSER = init_parsing_model(path, device=device)


### ------------------------------ STARTUP LOGS ------------------------------
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ⏳ Loading Face Analyser (this may download files)...")
load_face_analyser_model()
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ✅ Face Analyser Loaded.")

print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ⏳ Loading Face Swapper...")
load_face_swapper_model()
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ✅ Face Swapper Loaded.")

print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 🚀 Launching Interface...")
### --------------------------------------------------------------------------

# ------------------ LOGGING HELPERS ------------------

def settings_to_dict(settings):
    """Converts the unreadable settings tuple into a clean dictionary."""
    (condition, detect_condition, detect_size, detect_thresh, face_scale, 
     face_enhancer_name, enable_face_parser, mask_includes, mask_soft_iterations,
     enable_laplacian_blend, crop_mask, blur_amount, erode_amount) = settings
     
    return {
        "Swap Condition": condition,
        "Detection": f"{detect_condition} (Size: {detect_size}, Thresh: {detect_thresh})",
        "Face Scale": face_scale,
        "Enhancer": face_enhancer_name,
        "Parsing": f"{'On' if enable_face_parser else 'Off'} {mask_includes}",
        "Blending": f"Laplacian: {enable_laplacian_blend}",
        "Crop (T,B,L,R)": crop_mask,
        "Masking": f"Blur: {blur_amount}, Erode: {erode_amount}"
    }

def log_json(title, data):
    """Pretty prints a dictionary as a JSON block in the console."""
    json_str = json.dumps(data, indent=4, default=str)
    print(f"\n╔════════════════════ {title.upper()} ════════════════════╗")
    print(json_str)
    print(f"╚════════════════════{'═' * len(title)}════════════════════╝\n")

# -----------------------------------------------------

# ------------------ JOB & PARSING HELPERS ------------------

def generate_job_id(video_basename, source_data, settings):
    """
    Creates a unique ID based on the input parameters.
    Format: VideoName_SourceFace_SettingsHash
    """
    # 1. Determine Source Name
    if isinstance(source_data, tuple) and len(source_data) == 2:
        # Standard Mode: (Path, Age)
        src_path = source_data[0]
        # Handle case where src_path might be None
        if src_path:
            src_name = os.path.splitext(os.path.basename(src_path))[0]
        else:
            src_name = "Unknown_Source"
    else:
        # Specific Mode or Complex
        src_name = "Specific_Face"

    # 2. Extract Key Settings
    # settings = (condition, detect_condition, ..., enhancer, ..., crop_mask, ...)
    # indices: 0=condition, 5=enhancer, 10=crop_mask
    config_str = f"{settings[0]}_{settings[5]}_{settings[10]}"
    
    # 3. Create Short Hash
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:6]
    
    return f"{video_basename}_{src_name}_{config_hash}"

def get_face_hash(target_embedding, source_name, enhancer_name):
    """Generate a hash based on target, source, and settings"""
    # Use part of embedding + source name + enhancer to ensure uniqueness
    emb_str = str(target_embedding[:20]) 
    key = f"{emb_str}_{source_name}_{enhancer_name}"
    return hashlib.md5(key.encode()).hexdigest()

def parse_override_config(config_str, current_settings, current_source_data, src_root_dir):
    """
    Parses a config string (e.g. "rtBV") and returns updated (settings, source_data).
    """
    if not config_str:
        return current_settings, current_source_data

    # Settings is a tuple, convert to list to modify
    new_settings = list(current_settings)
    
    # Default behavior: Reset crops to 0,511,0,511 before applying new ones?
    # Yes, usually an override specifies exact crops.
    ct, cb, cl, cr = 0, 511, 0, 511
    
    # 1. Condition (1st char)
    # Check if first char is a condition code
    model_start = 0
    new_cond = new_settings[0]
    
    if len(config_str) > 0:
        first_char = config_str[0].lower()
        if first_char in CONDITION_MAP:
            new_cond = CONDITION_MAP[first_char]
            model_start = 1
    
    # 2. Crops (2nd char, optional)
    if len(config_str) > 1:
        second_char = config_str[1].lower()
        if second_char in CROP_MAP:
            # "t": (20, 100) -> Index 20 is Top Crop in 'swap_inputs', 
            # BUT here 'current_settings' is the packed tuple from process().
            # In process() settings tuple: Index 10 is crop_mask (t, b, l, r)
            val = CROP_MAP[second_char][1]
            
            if second_char == 't': ct = val
            elif second_char == 'b': cb = val
            elif second_char == 'l': cl = val
            elif second_char == 'r': cr = val
            
            model_start = 2
            
    # 3. Model Name (Rest of string)
    model_name = config_str[model_start:]
    
    # Update Settings List
    new_settings[0] = new_cond
    new_settings[10] = (ct, cb, cl, cr) # Update crop_mask
    
    # Update Source Data
    new_source_data = current_source_data
    if model_name:
        # We need to find the model file in source_directory/m
        if src_root_dir and os.path.isdir(os.path.join(src_root_dir, "m")):
            # Look for any extension
            candidates = glob.glob(os.path.join(src_root_dir, "m", f"{model_name}.*"))
            if candidates:
                # Update to (Path, Age)
                new_source_data = (candidates[0], 25)
                print(f"   -> Override Model found: {os.path.basename(candidates[0])}")
            else:
                print(f"⚠️ Override Model '{model_name}' not found in {os.path.join(src_root_dir, 'm')}")
        else:
            print("⚠️ Cannot search for model: Source Directory invalid.")

    return tuple(new_settings), new_source_data

def parse_batch_string(batch_str):
    """
    Parses strings like "5-10", "1,2,3" into a list of 0-based indices.
    """
    indices = set()
    if not batch_str: return []
    
    parts = str(batch_str).split(',')
    
    for part in parts:
        part = part.strip()
        if '-' in part:
            # Range "5-10"
            try:
                start, end = map(int, part.split('-'))
                # User uses 1-based (Batch 5), we use 0-based (Index 4)
                for i in range(start-1, end):
                    indices.add(i)
            except: pass
        else:
            # Single "5"
            try:
                val = int(part)
                indices.add(val - 1) 
            except: pass
            
    return sorted(list(indices))

def load_overrides(output_dir, job_name):
    """
    Reads overrides.json looking for the specific job_name (User's Output Name).
    """
    path = os.path.join(output_dir, "overrides.json")
    if not os.path.exists(path):
        return None
    
    try:
        with open(path, 'r') as f:
            data = json.load(f)
            
        # Look for the specific job name key (e.g., "Result1")
        if job_name in data:
            job_data = data[job_name]
            return {
                "active": True,
                "batches": parse_batch_string(job_data.get("batches", "")),
                "config": job_data.get("config", ""),
                "force": True
            }
    except Exception as e:
        print(f"⚠️ Error reading overrides.json: {e}")

# -----------------------------------------------------------

## ------------------------------ JOB MANAGER ------------------------------

class JobManager:
    def __init__(self, output_dir):
        self.db_path = os.path.join(output_dir, "job_history.json")
        self.output_dir = output_dir
        self.ensure_db()

    def ensure_db(self):
        # 1. Create the directory if it doesn't exist
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir, exist_ok=True)
            
        # 2. Create the JSON file if it doesn't exist
        if not os.path.exists(self.db_path):
            with open(self.db_path, 'w') as f:
                json.dump({}, f)

    def load_jobs(self):
        try:
            with open(self.db_path, 'r') as f:
                return json.load(f)
        except:
            return {}

    def save_jobs(self, jobs):
        with open(self.db_path, 'w') as f:
            json.dump(jobs, f, indent=4)

    def create_job(self, job_id, total_frames, batch_size, user_output_name=""):
        """
        Creates a new job entry. 
        job_id: The deterministic hash (Video_Source_Hash)
        user_output_name: The name the user typed in the UI (e.g. "Result1")
        """
        jobs = self.load_jobs()
        
        # Only create if it doesn't exist (to preserve progress)
        if job_id not in jobs:
            # We use a dedicated '_jobs' folder for temp files based on the Hash ID.
            # This prevents collision if the user reuses "Result1" for different models.
            job_temp_path = os.path.join(self.output_dir, "_jobs", job_id, "temp")
            
            jobs[job_id] = {
                "status": "PENDING",
                "user_name_ref": user_output_name, # Store what the user called it
                "total_frames": total_frames,
                "batch_size": batch_size,
                "processed_batches": [],
                "last_update": str(datetime.datetime.now()),
                "temp_dir": job_temp_path 
            }
            self.save_jobs(jobs)
        else:
            # If job exists, update the user name ref in case it changed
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
            jobs[job_id]["last_update"] = str(datetime.datetime.now())
            self.save_jobs(jobs)
            
    def get_job_status(self, job_id):
        jobs = self.load_jobs()
        return jobs.get(job_id, None)

    def list_resumable_jobs(self):
        jobs = self.load_jobs()
        resumable = []
        for jid, data in jobs.items():
            if data["status"] in ["PROCESSING", "PENDING", "FAILED"]:
                resumable.append(f"{jid} | {len(data['processed_batches'])} batches done")
        return resumable

# ------------------ SERIALIZER ------------------

class SimpleFace:
    """A flexible container that behaves like an InsightFace object"""
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

class FaceSerializer:
    @staticmethod
    def to_dict(face):
        """Convert InsightFace object to dict for JSON serialization"""
        return {
            "bbox": face.bbox.tolist() if isinstance(face.bbox, np.ndarray) else face.bbox,
            "kps": face.kps.tolist() if isinstance(face.kps, np.ndarray) else face.kps,
            "det_score": float(face.det_score),
            "embedding": face.embedding.tolist() if isinstance(face.embedding, np.ndarray) else face.embedding,
            "gender": int(face.gender) if hasattr(face, 'gender') else 0, 
            "sex": face.sex if hasattr(face, 'sex') else 'U',
            "age": int(face.age) if hasattr(face, 'age') else 0
        }

    @staticmethod
    def from_dict(data):
        """Reconstruct into a SimpleFace object"""
        # We use SimpleFace instead of the library's Face class to avoid attribute errors
        return SimpleFace(
            bbox=np.array(data["bbox"]),
            kps=np.array(data["kps"]),
            det_score=data["det_score"],
            embedding=np.array(data["embedding"]),
            gender=data.get("gender", 0),
            sex=data.get("sex", "U"),
            age=data.get("age", 0)
        )

## ------------------------------ CHUNK WORKER ------------------------------
def get_cached_analysis(frame_paths, analyser, cache_dir):
    """
    Checks for existing .json files for frames. 
    Loads them if found.
    Analyzes and saves to JSON if not found.
    """
    if not os.path.exists(cache_dir):
        try:
            os.makedirs(cache_dir, exist_ok=True)
        except: pass

    results = []
    
    for path in frame_paths:
        base_name = os.path.basename(path)
        json_name = os.path.splitext(base_name)[0] + ".json"
        json_path = os.path.join(cache_dir, json_name)

        # 1. Try to Load
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    # Reconstruct objects
                    faces = [FaceSerializer.from_dict(d) for d in data]
                    results.append(faces)
                    continue 
            except Exception as e:
                print(f"⚠️ Cache corrupted for {base_name}, re-analyzing: {e}")
        
        # 2. Analyze
        try:
            img = cv2.imread(path)
            if img is None:
                results.append([])
                continue
            
            # Run detection
            faces = analyser.get(img)
            results.append(faces)
            
            # 3. Save to JSON
            try:
                faces_data = [FaceSerializer.to_dict(f) for f in faces]
                with open(json_path, 'w') as f:
                    json.dump(faces_data, f)
            except Exception as e:
                print(f"⚠️ Could not save cache for {base_name}: {e}")
            
        except Exception as e:
            print(f"❌ Analysis failed for {path}: {e}")
            results.append([])
            
    return results

def process_frames_chunk(chunk_paths, source_data, settings, base_cache_dir):
    """
    Processes a chunk with detailed console stats.
    """
    global FACE_ANALYSER, FACE_SWAPPER, FACE_ENHANCER, FACE_PARSER, BATCH_SIZE, device
    from face_analyser import analyse_face 
    
    # Stats Counters
    stats = {
        "frames": len(chunk_paths),
        "faces_detected": 0,
        "cache_hits": 0,
        "gpu_generations": 0,
        "errors": 0
    }

    # Setup Cache Paths
    job_folder = os.path.dirname(base_cache_dir)
    swap_cache_dir = os.path.join(job_folder, "swap_cache")
    os.makedirs(swap_cache_dir, exist_ok=True)
    
    # Unpack Settings
    (condition, detect_condition, detect_size, detect_thresh, face_scale, 
     face_enhancer_name, enable_face_parser, mask_includes, mask_soft_iterations,
     enable_laplacian_blend, crop_mask, blur_amount, erode_amount) = settings

    # ------------------ STEP 1: ANALYSIS ------------------
    try:
        # Get Analysis from JSON Cache
        raw_faces_list = get_cached_analysis(chunk_paths, FACE_ANALYSER, base_cache_dir)
        
        analysed_targets = []
        num_faces_per_frame = []
        source_name = "unknown"

        # Prepare Source Face
        if isinstance(source_data, tuple) and len(source_data) == 2 and isinstance(source_data[1], int):
             source_path = source_data[0]
             if os.path.exists(source_path):
                 src_img = cv2.imread(source_path)
                 source_face = analyse_face(src_img, FACE_ANALYSER, return_single_face=True)
                 source_name = os.path.splitext(os.path.basename(source_path))[0]
             else:
                 return False
        else:
             print("⚠️ specific face logic partial implementation")
             source_face = None

        if source_face is None: return False
        
        # Filter Targets
        for i, raw_faces in enumerate(raw_faces_list):
            stats["faces_detected"] += len(raw_faces)
            
            if not raw_faces:
                analysed_targets.append([])
                num_faces_per_frame.append(0)
                continue
            
            filtered_faces = []
            if condition == 'All Male': filtered_faces = [f for f in raw_faces if f.sex == 'M']
            elif condition == 'All Female': filtered_faces = [f for f in raw_faces if f.sex == 'F']
            elif condition == 'All Face': filtered_faces = raw_faces
            else: filtered_faces = raw_faces 

            if not filtered_faces:
                analysed_targets.append([])
                num_faces_per_frame.append(0)
                continue

            # Sort
            if condition == 'Left Most': filtered_faces = sorted(filtered_faces, key=lambda f: f.bbox[0])[:1]
            elif condition == 'Right Most': filtered_faces = sorted(filtered_faces, key=lambda f: f.bbox[0], reverse=True)[:1]
            elif condition == 'Top Most': filtered_faces = sorted(filtered_faces, key=lambda f: f.bbox[1])[:1]
            elif condition == 'Bottom Most': filtered_faces = sorted(filtered_faces, key=lambda f: f.bbox[1], reverse=True)[:1]
            elif condition == 'Biggest': filtered_faces = sorted(filtered_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)[:1]
            elif condition == 'Smallest': filtered_faces = sorted(filtered_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))[:1]
            
            analysed_targets.append(filtered_faces)
            num_faces_per_frame.append(len(filtered_faces))

    except Exception as e:
        print(f"❌ Analysis error: {e}")
        return False

    # ------------------ STEP 2: SMART SWAP ------------------
    preds = []
    matrs = []
    
    flat_frames = []
    flat_targets = []
    flat_sources = []
    
    total_faces = sum(len(t) for t in analysed_targets)
    final_preds = [None] * total_faces
    final_matrs = [None] * total_faces
    
    todo_indices = [] 
    global_face_idx = 0
    
    for frame_idx, targets in enumerate(analysed_targets):
        for target in targets:
            face_hash = get_face_hash(target.embedding, source_name, face_enhancer_name)
            cache_img_path = os.path.join(swap_cache_dir, f"{face_hash}.jpg")
            cache_mat_path = os.path.join(swap_cache_dir, f"{face_hash}.npy")
            
            if os.path.exists(cache_img_path) and os.path.exists(cache_mat_path):
                try:
                    final_preds[global_face_idx] = cv2.imread(cache_img_path)
                    final_matrs[global_face_idx] = np.load(cache_mat_path)
                    stats["cache_hits"] += 1
                except:
                    flat_frames.append(chunk_paths[frame_idx])
                    flat_targets.append(target)
                    flat_sources.append(source_face)
                    todo_indices.append(global_face_idx)
            else:
                flat_frames.append(chunk_paths[frame_idx])
                flat_targets.append(target)
                flat_sources.append(source_face)
                todo_indices.append(global_face_idx)
            
            global_face_idx += 1

    # 3. Process the "MISS" items
    if flat_frames:
        try:
            stats["gpu_generations"] = len(flat_targets)
            batch_preds = []
            batch_matrs = []
            
            for bp, bm in FACE_SWAPPER.batch_forward(flat_frames, flat_targets, flat_sources):
                batch_preds.extend(bp)
                batch_matrs.extend(bm)
                
            for i, (pred, matr) in enumerate(zip(batch_preds, batch_matrs)):
                final_idx = todo_indices[i]
                final_preds[final_idx] = pred
                final_matrs[final_idx] = matr
                
                tgt = flat_targets[i]
                fh = get_face_hash(tgt.embedding, source_name, face_enhancer_name)
                cp_img = os.path.join(swap_cache_dir, f"{fh}.jpg")
                cp_mat = os.path.join(swap_cache_dir, f"{fh}.npy")
                try:
                    cv2.imwrite(cp_img, pred)
                    np.save(cp_mat, matr)
                except: pass
                
        except Exception as e:
             print(f"❌ Swapper error: {e}")
             return False

    preds = final_preds
    matrs = final_matrs
    if device == "cuda": torch.cuda.empty_cache()

    # ------------------ STEP 3: ENHANCE ------------------
    if face_enhancer_name != "NONE" and FACE_ENHANCER is not None:
        try:
            enhancer_model, enhancer_model_runner = FACE_ENHANCER
            for idx, pred in enumerate(preds):
                if pred is None: continue
                pred = enhancer_model_runner(pred, enhancer_model)
                preds[idx] = cv2.resize(pred, (512, 512))
        except Exception as e:
             print(f"⚠️ Enhancement failed: {e}")
    
    if device == "cuda": torch.cuda.empty_cache()

    # ------------------ STEP 4: PARSE ------------------
    masks = []
    if enable_face_parser and FACE_PARSER is not None:
        try:
            includes = mask_regions_to_list(mask_includes)
            valid_preds = [p for p in preds if p is not None]
            
            if valid_preds:
                batch_masks_flat = []
                for batch_mask in get_parsed_mask(FACE_PARSER, valid_preds, classes=includes, device=device, batch_size=BATCH_SIZE, softness=int(mask_soft_iterations)):
                     batch_masks_flat.append(batch_mask)
                
                if batch_masks_flat:
                    batch_masks_flat = np.concatenate(batch_masks_flat, axis=0)
                
                masks = [None] * len(preds)
                valid_idx = 0
                for i, p in enumerate(preds):
                    if p is not None and valid_idx < len(batch_masks_flat):
                        masks[i] = batch_masks_flat[valid_idx]
                        valid_idx += 1
            else:
                masks = [None] * len(preds)
                
        except Exception as e:
             print(f"⚠️ Parsing failed: {e}")
             masks = [None] * len(preds)
    else:
        masks = [None] * len(preds)

    if device == "cuda": torch.cuda.empty_cache()

    # ------------------ STEP 5: SPLIT & PASTE ------------------
    split_preds = split_list_by_lengths(preds, num_faces_per_frame)
    split_matrs = split_list_by_lengths(matrs, num_faces_per_frame)
    split_masks = split_list_by_lengths(masks, num_faces_per_frame)

    def paste_worker(idx, frame_path):
        try:
            if num_faces_per_frame[idx] == 0:
                return True

            whole_img = cv2.imread(frame_path)
            blend_method = 'laplacian' if enable_laplacian_blend else 'linear'
            
            if idx >= len(split_preds): return True

            frame_preds = split_preds[idx]
            frame_matrs = split_matrs[idx]
            frame_masks = split_masks[idx]

            for p, m, mask in zip(frame_preds, frame_matrs, frame_masks):
                if p is None: continue 
                
                p = cv2.resize(p, (512,512))
                if mask is not None: mask = cv2.resize(mask, (512,512))
                m /= 0.25
                whole_img = paste_to_whole(
                    p, whole_img, m, mask=mask, crop_mask=crop_mask, 
                    blend_method=blend_method, blur_amount=blur_amount, erode_amount=erode_amount
                )
            cv2.imwrite(frame_path, whole_img)
            return True
        except Exception as e:
            print(f"Error pasting {frame_path}: {e}")
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(paste_worker, i, f) for i, f in enumerate(chunk_paths)]
        for future in concurrent.futures.as_completed(futures): pass

    # Cleanup
    del preds, matrs, masks, split_preds, split_matrs, split_masks
    if device == "cuda": torch.cuda.empty_cache()
    import gc
    gc.collect()

    # LOG STATS
    print(f"   [Stats] Frames: {stats['frames']} | Faces: {stats['faces_detected']} | 💾 Cached: {stats['cache_hits']} | ⚡ GPU: {stats['gpu_generations']}")
    
    return True

## ------------------------------ MAIN PROCESS ------------------------------


def process(
    input_type,
    image_path,
    video_path,
    directory_path,
    source_path,
    output_path,
    output_name,
    keep_output_sequence,
    condition,
    age,
    distance,
    face_enhancer_name,
    enable_face_parser,
    mask_includes,
    mask_soft_kernel,
    mask_soft_iterations,
    blur_amount,
    erode_amount,
    face_scale,
    enable_laplacian_blend,
    crop_top,
    crop_bott,
    crop_left,
    crop_right,
    show_output,
    batch_seconds, 
    *specifics,
):
    global WORKSPACE
    global OUTPUT_FILE
    global PREVIEW
    WORKSPACE, OUTPUT_FILE, PREVIEW = None, None, None

    ## ------------------------------ GUI UPDATE FUNC ------------------------------

    def ui_before():
        return (
            gr.update(visible=True, value=PREVIEW),
            gr.update(interactive=False),
            gr.update(interactive=False),
            gr.update(visible=False),
        )

    def ui_after():
        return (
            gr.update(visible=True, value=PREVIEW),
            gr.update(interactive=True),
            gr.update(interactive=True),
            gr.update(visible=False),
        )

    def ui_after_vid():
        return (
            gr.update(visible=False),
            gr.update(interactive=True),
            gr.update(interactive=True),
            gr.update(value=OUTPUT_FILE, visible=True),
        )

    start_time = time.time()
    total_exec_time = lambda start_time: divmod(time.time() - start_time, 60)
    get_finsh_text = lambda start_time: f"✔️ Completed in {int(total_exec_time(start_time)[0])} min {int(total_exec_time(start_time)[1])} sec./n Saved to {OUTPUT_FILE}"

    ## ------------------------------ PREPARE INPUTS & LOAD MODELS ------------------------------

    

    yield "### \n 🌀 Loading face analyser model...", *ui_before()
    load_face_analyser_model()

    yield "### \n ⚙️ Loading face swapper model...", *ui_before()
    load_face_swapper_model()

    if face_enhancer_name != "NONE":
        if face_enhancer_name not in cv2_interpolations:
            yield f"### \n 💡 Loading {face_enhancer_name} model...", *ui_before()
        FACE_ENHANCER = load_face_enhancer_model(name=face_enhancer_name, device=device)
    else:
        FACE_ENHANCER = None

    if enable_face_parser:
        yield "### \n 📀 Loading face parsing model...", *ui_before()
        load_face_parser_model()

    includes = mask_regions_to_list(mask_includes)
    specifics = list(specifics)
    half = len(specifics) // 2
    sources = specifics[:half]
    specifics = specifics[half:]
    if crop_top > crop_bott:
        crop_top, crop_bott = crop_bott, crop_top
    if crop_left > crop_right:
        crop_left, crop_right = crop_right, crop_left
    crop_mask = (crop_top, 511-crop_bott, crop_left, 511-crop_right)

    def swap_process(image_sequence):
        ## ------------------------------ CONTENT CHECK ------------------------------

    
        yield "### \n 🧿 Analysing face data...", *ui_before()
        if condition != "Specific Face":
            source_data = source_path, age
        else:
            source_data = ((sources, specifics), distance)
        try:
            analysed_targets, analysed_sources, whole_frame_list, num_faces_per_frame = get_analysed_data(
                FACE_ANALYSER,
                image_sequence,
                source_data,
                swap_condition=condition,
                detect_condition=DETECT_CONDITION,
                scale=face_scale
            )
        except Exception as e:
            print(f"❌ skipping image. Error during analysis: {e}")
            
            # If this is a single image (Image Mode) and not a video frame sequence
            if len(image_sequence) == 1:
                old_path = image_sequence[0]
                # Check if the file exists (it should, as we saved it before processing)
                if os.path.exists(old_path):
                    dir_name = os.path.dirname(old_path)
                    file_name = os.path.basename(old_path)
                    new_name = "x_" + file_name
                    new_path = os.path.join(dir_name, new_name)
                    
                    try:
                        # Close any open handles just in case (cv2 usually releases, but good practice)
                        os.rename(old_path, new_path)
                        print(f"⚠️ Renamed failed output to: {new_name}")
                        
                        # Update the global variable so Batch Process logs the correct new name
                        global OUTPUT_FILE
                        OUTPUT_FILE = new_path
                    except Exception as rename_err:
                        print(f"Could not rename file: {rename_err}")
            
            yield f"### \n ⚠️ Analysis failed. Skipped.", *ui_before()
            return

        ## ------------------------------ SWAP FUNC ------------------------------

        yield "### \n 🧶 Generating faces...", *ui_before()
        preds = []
        matrs = []
        count = 0
        global PREVIEW
        for batch_pred, batch_matr in FACE_SWAPPER.batch_forward(whole_frame_list, analysed_targets, analysed_sources):
            preds.extend(batch_pred)
            matrs.extend(batch_matr)
            EMPTY_CACHE()
            count += 1

            if USE_CUDA:
                image_grid = create_image_grid(batch_pred, size=128)
                if show_output:
                    PREVIEW = image_grid[:, :, ::-1]
                else:
                    PREVIEW = None
                
            yield f"### \n 🧩 Generating face Batch {count}", *ui_before()

        ## ------------------------------ FACE ENHANCEMENT ------------------------------

        generated_len = len(preds)
        if face_enhancer_name != "NONE":
            yield f"### \n 🎲 Upscaling faces with {face_enhancer_name}...", *ui_before()
            for idx, pred in tqdm(enumerate(preds), total=generated_len, desc=f"Upscaling with {face_enhancer_name}"):
                enhancer_model, enhancer_model_runner = FACE_ENHANCER
                pred = enhancer_model_runner(pred, enhancer_model)
                preds[idx] = cv2.resize(pred, (512,512))
        EMPTY_CACHE()

        ## ------------------------------ FACE PARSING ------------------------------

        if enable_face_parser:
            yield "### \n 🎨 Face-parsing mask...", *ui_before()
            masks = []
            count = 0
            for batch_mask in get_parsed_mask(FACE_PARSER, preds, classes=includes, device=device, batch_size=BATCH_SIZE, softness=int(mask_soft_iterations)):
                masks.append(batch_mask)
                EMPTY_CACHE()
                count += 1

                if len(batch_mask) > 1:
                    image_grid = create_image_grid(batch_mask, size=128)
                    PREVIEW = image_grid[:, :, ::-1]
                    yield f"### \n 🪙 Face parsing Batch {count}", *ui_before()
            masks = np.concatenate(masks, axis=0) if len(masks) >= 1 else masks
        else:
            masks = [None] * generated_len

        ## ------------------------------ SPLIT LIST ------------------------------

        split_preds = split_list_by_lengths(preds, num_faces_per_frame)
        del preds
        split_matrs = split_list_by_lengths(matrs, num_faces_per_frame)
        del matrs
        split_masks = split_list_by_lengths(masks, num_faces_per_frame)
        del masks

        ## ------------------------------ PASTE-BACK ------------------------------

        yield "### \n 🧿 Pasting back...", *ui_before()
        def post_process(frame_idx, frame_img, split_preds, split_matrs, split_masks, enable_laplacian_blend, crop_mask, blur_amount, erode_amount):
            whole_img_path = frame_img
            whole_img = cv2.imread(whole_img_path)
            blend_method = 'laplacian' if enable_laplacian_blend else 'linear'
            for p, m, mask in zip(split_preds[frame_idx], split_matrs[frame_idx], split_masks[frame_idx]):
                p = cv2.resize(p, (512,512))
                mask = cv2.resize(mask, (512,512)) if mask is not None else None
                m /= 0.25
                whole_img = paste_to_whole(p, whole_img, m, mask=mask, crop_mask=crop_mask, blend_method=blend_method, blur_amount=blur_amount, erode_amount=erode_amount)
            cv2.imwrite(whole_img_path, whole_img)

        def concurrent_post_process(image_sequence, *args):
            with concurrent.futures.ThreadPoolExecutor() as executor:
                futures = []
                for idx, frame_img in enumerate(image_sequence):
                    future = executor.submit(post_process, idx, frame_img, *args)
                    futures.append(future)

                for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Pasting back"):
                    result = future.result()

        concurrent_post_process(
            image_sequence,
            split_preds,
            split_matrs,
            split_masks,
            enable_laplacian_blend,
            crop_mask,
            blur_amount,
            erode_amount
        )


    if keep_output_sequence:
        # Create a new filename with a timestamp
        timestamp = f"_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
    else:
        timestamp = ""
    ## ------------------------------ IMAGE ------------------------------

    if input_type == "Image":
        print(f"--- Image Mode. Target: {image_path}. Source: {source_path} ---")
        
        target = cv2.imread(image_path)
        output_file = os.path.join(output_path, f"{output_name}{timestamp}.png")

        cv2.imwrite(output_file, target)

        for info_update in swap_process([output_file]):
            yield info_update

        OUTPUT_FILE = output_file
        WORKSPACE = output_path
        if show_output:
            PREVIEW = cv2.imread(output_file)[:, :, ::-1]
        else:
            PREVIEW = None
        
        print("Saving to:",output_file)
        yield get_finsh_text(start_time), *ui_after()

    ## ------------------------------ VIDEO (FINAL INTEGRATION) ------------------------------

    elif input_type == "Video":
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        print(f"--- Video Mode: {video_basename} ---")
        
        # 1. SETUP CENTRAL CACHE (Shared Assets)
        # Structure: Output/_CACHE/VideoName/{frames, analysis}
        cache_root = os.path.join(output_path, "_CACHE", video_basename)
        frames_cache_dir = os.path.join(cache_root, "frames")
        # Analysis cache is shared so A-B and A-C can reuse detection
        analysis_cache_dir = os.path.join(cache_root, "analysis")
        
        os.makedirs(frames_cache_dir, exist_ok=True)
        os.makedirs(analysis_cache_dir, exist_ok=True)
        
        # 2. EXTRACT FRAMES (If missing in Central Cache)
        image_sequence = glob.glob(os.path.join(frames_cache_dir, "frame_*.jpg"))
        
        # Sort numerically
        if image_sequence:
            try:
                image_sequence.sort(key=lambda f: int(os.path.basename(f).split('_')[1].split('.')[0]))
            except: image_sequence.sort()
            print(f"✅ Found {len(image_sequence)} frames in central cache.")
        
        # Get FPS
        try:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
        except: fps = 30.0
        if fps <= 0: fps = 30.0

        if len(image_sequence) == 0:
            print(f"⏳ Central cache empty. Extracting frames...")
            yield f"### \n ⏳ Extracting video frames to cache...", *ui_before()
            
            cap = cv2.VideoCapture(video_path)
            curr_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame_path = os.path.join(frames_cache_dir, f"frame_{curr_idx}.jpg")
                cv2.imwrite(frame_path, frame)
                image_sequence.append(frame_path)
                curr_idx += 1
            cap.release()
            print(f"✅ Extracted {len(image_sequence)} frames.")

        # 3. PREPARE SETTINGS & ID
        if condition != "Specific Face":
            source_data = (source_path, age)
        else:
            source_data = ((sources, specifics), distance)

        settings = (
            condition, DETECT_CONDITION, DETECT_SIZE, DETECT_THRESH, 
            face_scale, face_enhancer_name, enable_face_parser, 
            mask_includes, mask_soft_iterations, enable_laplacian_blend, 
            crop_mask, blur_amount, erode_amount
        )

        # GENERATE DETERMINISTIC JOB ID (Video + Source + Config Hash)
        job_id = generate_job_id(video_basename, source_data, settings)
        print(f"🆔 Internal Job ID: {job_id}")

        # LOG JOB DETAILS
        job_details = {
            "Video": video_basename,
            "Job ID": job_id,
            "Output Name": output_name,
            "Source": os.path.basename(source_data[0]) if isinstance(source_data, tuple) else "Specific",
            "Settings": settings_to_dict(settings)
        }
        log_json("NEW JOB STARTED", job_details)

        # 4. REGISTER JOB
        job_mgr = JobManager(output_path)
        try:
            secs = float(batch_seconds)
        except (ValueError, TypeError):
            secs = 60.0 # Valor por defecto si falla
        if secs <= 0: secs = 60.0
        chunk_limit = int(fps * secs)

        # Register with the Hash ID, but store User Name for reference
        job_mgr.create_job(job_id, len(image_sequence), chunk_limit, user_output_name=output_name)
        
        # 5. PREPARE JOB TEMP (Data Safety)
        # We copy frames here to process, keeping Central Cache clean
        job_temp_dir = os.path.join(output_path, output_name, "temp")
        if not os.path.exists(job_temp_dir):
            os.makedirs(job_temp_dir, exist_ok=True)
        
        # 6. PROCESSING LOOP
        status_now = job_mgr.get_job_status(job_id)
        chunk_size = status_now["batch_size"]
        
        chunks = [image_sequence[i:i + chunk_size] for i in range(0, len(image_sequence), chunk_size)]
        
        print(f"📊 Job '{output_name}' ({job_id}): Processing {len(image_sequence)} frames in {len(chunks)} chunks.")

        # Check for Overrides using User's Output Name (e.g., "Result1")
        override_conf = load_overrides(output_path, output_name)
        if override_conf: 
            print(f"⚙️ OVERRIDE ACTIVE for {output_name}: {override_conf}")

        for i, source_chunk_paths in tqdm(enumerate(chunks), total=len(chunks), desc="Processing Batches", unit="chunk"):
        
            # Logic to determine if we run this batch
            is_done = i in status_now["processed_batches"]
            should_run = False
        
            # Local settings for this batch
            current_batch_settings = settings
            current_batch_source = source_data
            batch_status = "NORMAL"

            if override_conf and i in override_conf["batches"]:
                should_run = True
                batch_status = "OVERRIDE"
            
                # Parse config
                current_batch_settings, current_batch_source = parse_override_config(
                    override_conf['config'], settings, source_data, source_directory
                )
            
                # LOG OVERRIDE DETAILS
                override_details = {
                    "Batch": i + 1,
                    "Config Code": override_conf['config'],
                    "New Settings": settings_to_dict(current_batch_settings)
                }
                log_json(f"⚡ BATCH {i+1} OVERRIDE", override_details)

            elif not is_done:
                should_run = True
        
            if not should_run: 
                continue

            # Copy frames from Central Cache to Job Temp
            job_chunk_paths = []
            for src_path in source_chunk_paths:
                fname = os.path.basename(src_path)
                dst_path = os.path.join(job_temp_dir, fname)
                # Only copy if not exists or if we are forcing an override
                if not os.path.exists(dst_path) or override_conf:
                    shutil.copy2(src_path, dst_path)
                job_chunk_paths.append(dst_path)

            yield f"### \n ♻️ Processing Batch {i+1}/{len(chunks)}...", *ui_before()
            
            # Run Worker
            # Note: We pass analysis_cache_dir (Shared) but process on job_chunk_paths (Temp)
            success = process_frames_chunk(job_chunk_paths, current_batch_source, current_batch_settings, analysis_cache_dir)
            
            if not success:
                print(f"❌ Batch {i+1} failed.")
                yield f"### \n ❌ Error in Batch {i+1}.", *ui_before()
                return 
                
            job_mgr.update_batch_complete(job_id, i)
            status_now = job_mgr.get_job_status(job_id)
            
            if show_output and len(job_chunk_paths) > 0:
                last_frame = cv2.imread(job_chunk_paths[-1])
                PREVIEW = last_frame[:, :, ::-1]
                yield f"### \n ✅ Batch {i+1} Done.", *ui_before()

        # 7. MERGE VIDEO
        yield "### \n ⌛ Merging sequence...", *ui_before()
        ts = f"_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}" if keep_output_sequence else ""
        output_video_path = os.path.join(output_path, output_name + ts + ".mp4")
        
        # Gather frames from Job Temp
        final_frames = glob.glob(os.path.join(job_temp_dir, "frame_*.jpg"))
        try: final_frames.sort(key=lambda f: int(os.path.basename(f).split('_')[1].split('.')[0]))
        except: final_frames.sort()
        
        try:
            merge_img_sequence_from_ref(video_path, final_frames, output_video_path)
            
            # We don't mark complete if using overrides, as we might want to do more overrides later.
            if not override_conf:
                job_mgr.complete_job(job_id)
            
            if delete_temp_files and not override_conf:
                 yield "### \n ⌛ Removing temporary files...", *ui_before()
                 shutil.rmtree(job_temp_dir)
            
            WORKSPACE = output_path
            OUTPUT_FILE = output_video_path
            yield get_finsh_text(start_time), *ui_after_vid()
            
        except Exception as e:
            print(f"Merge Error: {e}")
            yield f"### \n ⚠️ Merge failed: {e}", *ui_before()
    ## ------------------------------ DIRECTORY ------------------------------

    elif input_type == "Directory":
        extensions = ["jpg", "jpeg", "png", "bmp", "tiff", "ico", "webp"]
        temp_path = os.path.join(output_path, output_name)
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)
        os.mkdir(temp_path)

        file_paths =[]
        for file_path in glob.glob(os.path.join(directory_path, "*")):
            if any(file_path.lower().endswith(ext) for ext in extensions):
                img = cv2.imread(file_path)
                new_file_path = os.path.join(temp_path, os.path.basename(file_path))
                cv2.imwrite(new_file_path, img)
                file_paths.append(new_file_path)

        for info_update in swap_process(file_paths):
            yield info_update

        PREVIEW = cv2.imread(file_paths[-1])[:, :, ::-1]
        WORKSPACE = temp_path
        OUTPUT_FILE = file_paths[-1]

        yield get_finsh_text(start_time), *ui_after()

    ## ------------------------------ STREAM ------------------------------

    elif input_type == "Stream":
        pass


## ------------------------------ GRADIO FUNC ------------------------------

def update_batch_info(video_path, seconds):
    if not video_path:
        return "No video loaded."
    if seconds is None or seconds <= 0:
        return "Invalid seconds."
        
    try:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        if fps <= 0: fps = 30 # Fallback
        
        frames_per_batch = int(fps * seconds)
        if frames_per_batch == 0: frames_per_batch = 1
        
        # Ceiling division to calculate total batches
        total_batches = -(-total_frames // frames_per_batch)
        
        return f"Frames/Batch: {frames_per_batch} | Batches/Video: {total_batches}"
    except Exception as e:
        return f"Error: {e}"

def update_radio(value):
    if value == "Image":
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
        )
    elif value == "Video":
        return (
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
        )
    elif value == "Directory":
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
        )
    elif value == "Stream":
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
        )


def swap_option_changed(value):
    if value.startswith("Age"):
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=True),
        )
    elif value == "Specific Face":
        return (
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
        )
    return gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)


def video_changed(video_path):
    sliders_update = gr.Slider.update
    button_update = gr.Button.update
    number_update = gr.Number.update

    if video_path is None:
        return (
            sliders_update(minimum=0, maximum=0, value=0),
            sliders_update(minimum=1, maximum=1, value=1),
            number_update(value=1),
        )
    try:
        clip = VideoFileClip(video_path)
        fps = clip.fps
        total_frames = clip.reader.nframes
        clip.close()
        return (
            sliders_update(minimum=0, maximum=total_frames, value=0, interactive=True),
            sliders_update(
                minimum=0, maximum=total_frames, value=total_frames, interactive=True
            ),
            number_update(value=fps),
        )
    except:
        return (
            sliders_update(value=0),
            sliders_update(value=0),
            number_update(value=1),
        )


def analyse_settings_changed(detect_condition, detection_size, detection_threshold):
    yield "### \n ⌛ Applying new values..."
    global FACE_ANALYSER
    global DETECT_CONDITION
    DETECT_CONDITION = detect_condition
    FACE_ANALYSER = insightface.app.FaceAnalysis(name="buffalo_l", providers=PROVIDER)
    FACE_ANALYSER.prepare(
        ctx_id=0,
        det_size=(int(detection_size), int(detection_size)),
        det_thresh=float(detection_threshold),
    )
    yield f"### \n ✔️ Applied detect condition:{detect_condition}, detection size: {detection_size}, detection threshold: {detection_threshold}"


def stop_running():
    global STREAMER
    if hasattr(STREAMER, "stop"):
        STREAMER.stop()
        STREAMER = None
    return "Cancelled"


def slider_changed(show_frame, video_path, frame_index):
    if not show_frame:
        return None, None
    if video_path is None:
        return None, None
    clip = VideoFileClip(video_path)
    frame = clip.get_frame(frame_index / clip.fps)
    frame_array = np.array(frame)
    clip.close()
    return gr.Image.update(value=frame_array, visible=True), gr.Video.update(
        visible=False
    )


def trim_and_reload(video_path, output_path, output_name, start_frame, stop_frame):
    yield video_path, f"### \n 🌈 Trimming video frame {start_frame} to {stop_frame}..."
    try:
        output_path = os.path.join(output_path, output_name)
        trimmed_video = trim_video(video_path, output_path, start_frame, stop_frame)
        yield trimmed_video, "### \n ✔️ Video trimmed and reloaded."
    except Exception as e:
        print(e)
        yield video_path, "### \n 🔥 Video trimming failed. See console for more info."

## ------------------------------ BATCH FUNC ------------------------------

def _handle_file_conflict(dest_path):
    """
    Helper function to generate a new, unique filename by appending a number.
    Example: 'my_file.txt' -> 'my_file (1).txt'
    """
    if not os.path.exists(dest_path):
        return dest_path
        
    base, ext = os.path.splitext(dest_path)
    counter = 1
    new_dest_path = f"{base} ({counter}){ext}"
    
    while os.path.exists(new_dest_path):
        counter += 1
        new_dest_path = f"{base} ({counter}){ext}"
        
    return new_dest_path

def move_folder(src=None, dest="./bin"):
    """
    Recursively moves/merges the contents of the source folder (src) 
    into the destination folder (dest), handling existing folders by merging 
    and resolving file conflicts by renaming.

    Args:
        src (str): The path to the source folder.
        dest (str): The path to the destination folder.
        
    Returns:
        str: The path to the destination folder, or None on critical error.
    """
    if not src or not os.path.isdir(src):
        print(f"🛑 Source path is invalid or not a directory: {src}")
        return None

    # Ensure the destination base directory exists
    os.makedirs(dest, exist_ok=True)

    print(f"📦 Starting merge/move from {src} to {dest}...")

    # Iterate through all entries (files and folders) in the source directory
    for entry_name in os.listdir(src):
        src_path = os.path.join(src, entry_name)
        dest_path = os.path.join(dest, entry_name)

        if os.path.isdir(src_path):
            # CONDITION 1: If the entry is a directory (folder)
            
            # Recursively call the function to merge the content
            print(f"📂 Merging folder: {entry_name}")
            move_folder(src_path, dest_path)
            
            # After merging, attempt to remove the now-empty {entry_name} folder
            try:
                os.rmdir(src_path)
            except OSError as e:
                # This should only happen if the source folder wasn't truly empty 
                # (e.g., hidden files, permission issues).
                print(f"⚠️ Could not remove source directory {src_path}: {e}")

        else:
            # CONDITION 2: If the entry is a file
            
            # Check for file name conflict at the destination
            if os.path.exists(dest_path):
                # Conflict detected, rename the source file before moving
                new_dest_path = _handle_file_conflict(dest_path)
                print(f"✏️ Conflict: Renaming {entry_name} to {os.path.basename(new_dest_path)}")
            else:
                # No conflict, use the original destination path
                new_dest_path = dest_path

            # Move the file (shutil.move works fine for files, even if dest is new)
            try:
                shutil.move(src_path, new_dest_path)
                print(f"✅ Moved file: {entry_name}")
            except Exception as e:
                print(f"❌ Failed to move file {src_path}: {e}")

    # After merging, attempt to remove the now-empty source folder
    try:
        os.rmdir(src)
    except OSError as e:
        print(f"⚠️ Could not remove source directory {src}: {e}")

    return dest

def delete_files_on_dir(dir, skip="_final"):
    """
    Permanently delete all files except whose name contains [skip]
    """
    print(f">>>>>>>Deleting temp files on {dir}")
    pattern = os.path.join(dir, "**", "*.*")  # match all files
    print(f">>>>>>>{pattern}")
    deleted = 0

    for file_path in glob.iglob(pattern, recursive=True):
        if os.path.isfile(file_path):

            #base, ext = os.path.splitext(os.path.basename(file_path))
            # skip anything that contains [skip]
            if skip in file_path:
                continue

            try:
                os.remove(file_path)
                deleted += 1
                print(f"Deleted: {file_path}")
            except Exception as e:
                print(f"Could not delete {file_path}: {e}")

    print(f"\n✅ Done. {deleted} files permanently deleted.")

def log_print(text):
    print(text)
    return f"{text}<br>"

def test(*swap_inputs):
    log_text=None
    print(">>>>> TEST CHUNK WORKER <<<<<")
    
    # 1. Setup Dummy Data
    output_path = swap_inputs[5]
    dummy_dir = os.path.join(output_path, "test_worker")
    os.makedirs(dummy_dir, exist_ok=True)
    
    # Create a black dummy image
    dummy_img_path = os.path.join(dummy_dir, "frame_0.jpg")
    cv2.imwrite(dummy_img_path, np.zeros((512, 512, 3), dtype=np.uint8))
    
    # 2. Prepare Settings (Mimicking what the GUI passes)
    # These indices match your 'process' function inputs
    settings = (
        "All Female",       # condition
        "best detection",   # detect_condition
        640,                # detect_size (hardcoded/global in app)
        0.6,                # detect_thresh (hardcoded/global)
        1.0,                # face_scale
        "NONE",             # face_enhancer_name (NONE for speed test)
        False,              # enable_face_parser
        [],                 # mask_includes
        10,                 # mask_soft_iterations
        True,               # enable_laplacian_blend
        (0,0,0,0),          # crop_mask
        0.1,                # blur_amount
        0.15                # erode_amount
    )
    
    # 3. Load Source Data (Use the uploaded image or source path)
    # If "Specific Face" isn't selected, it uses source_path
    source_path = swap_inputs[4] 
    if not source_path:
        yield "❌ Please upload a Source Image in the UI for this test."
        return
        
    source_data = (source_path, 25) # (Path, Age)

    yield f"Testing chunk worker on {dummy_img_path}..."
    
    # 4. Run the worker
    try:
        # Ensure models are loaded
        load_face_analyser_model()
        load_face_swapper_model()
        
        success = process_frames_chunk([dummy_img_path], source_data, settings)
        
        if success:
            yield "✅ Worker finished successfully! Image processed."
        else:
            yield "❌ Worker returned False."
            
    except Exception as e:
        yield f"🔥 Worker Crashed: {e}"
        print(e)

## ------------------------------ BATCH FUNC ------------------------------

def batch_process(*swap_inputs):
    log_text = f"STARTING BATCH PROCESS {datetime.datetime.now().strftime('%H:%M:%S, %d-%m-%Y')}"
    yield log_print(log_text)
    
    # --- CONFIG MAPPING ---
    # Indices in swap_inputs:
    # 20: Top, 21: Bott, 22: Left, 23: Right
    crops = {
        "t": (20, 100), 
        "b": (21, 400), 
        "l": (22, 100), 
        "r": (23, 400)
    }
    conditions = {
        '0': 'All Female', '1': 'All Male', 
        'l': 'Left Most', 'r': 'Right Most', 
        'u': 'Top Most', 'd': 'Bottom Most', 
        'm': 'Middle', 'b': 'Biggest', 's': 'Smallest'
    }
    media_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tiff', '.tif', '.heic', '.heif','.mp4')
    
    src_root = swap_inputs[25]
    res_root = swap_inputs[5]
    bin_root = swap_inputs[26]
    swap_inputs = list(swap_inputs)

    swap_inputs[11] = "GFPGAN" # Force Enhancer
    
    if not os.path.isdir(src_root):
        yield log_print(f"SOURCE PATH NOT FOUND: {src_root}")
        return

    # 1. Get Models
    models_dir = os.path.join(src_root, "m")
    if not os.path.isdir(models_dir):
        yield log_print(f"MODELS FOLDER NOT FOUND: {models_dir}")
        return
        
    available_models = []
    for f in glob.glob(os.path.join(models_dir, "*")):
        if os.path.isfile(f):
            name_no_ext = os.path.splitext(os.path.basename(f))[0]
            available_models.append(name_no_ext)
    available_models.sort()
    log_text += log_print(f"AVAILABLE MODELS: {available_models}")

    # 2. Process Scenes
    for scene_name in os.listdir(src_root):
        if scene_name == "m": continue

        scene_path = os.path.join(src_root, scene_name)
        if not os.path.isdir(scene_path): continue

        # Output folder for this scene
        swap_inputs[5] = os.path.join(res_root, scene_name)
        os.makedirs(swap_inputs[5], exist_ok=True)
        
        log_text += log_print(f"NEW SCENE: {scene_name}")
        yield log_text

        # Get config subfolders
        subfolders = [f for f in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, f))]
        
        for conf_name in subfolders:
            if conf_name == "Manual": continue

            conf_path = os.path.join(scene_path, conf_name)
            images = [f for f in glob.glob(os.path.join(conf_path, "*")) if f.lower().endswith(media_extensions)]
            
            if not images: continue

            log_text += log_print(f"\nPROCESSING FOLDER: {conf_name} ({len(images)} files)")
            yield log_text

            confs = conf_name.split('-')
            
            # Wildcard Detection: If segment is short (e.g. "rt", "00"), it's a wildcard
            wildcard_indices = [i for i, seg in enumerate(confs) if len(seg) <= 2]
            
            # Permutations
            if wildcard_indices:
                permutations = list(itertools.permutations(available_models, len(wildcard_indices)))
            else:
                permutations = [()]

            # Loop Images
            for idx, img in enumerate(images, 1):
                progress_text = f"Img {idx}/{len(images)}"
                
                # Loop Permutations
                for perm_idx, perm in enumerate(permutations):
                    current_img = img
                    swap_inputs[6] = f"{scene_name}" # Reset Output Name
                    
                    # Store crop settings to restore them after the chain
                    temp_crop_settings = swap_inputs[20:24] 

                    wildcard_counter = 0
                    
                    # Chain Processing
                    for conf_idx, conf in enumerate(confs):
                        final_tag = "_final" if conf_idx == len(confs) - 1 else ""
                        
                        # --- PARSING START ---
                        # 1. Reset Crops for this segment
                        # (We reset to defaults, or keep previous? Usually reset is safer for chains)
                        swap_inputs[20] = 0   # T
                        swap_inputs[21] = 511 # B
                        swap_inputs[22] = 0   # L
                        swap_inputs[23] = 511 # R

                        # 2. Condition
                        if conf:
                            c_char = conf[0].lower()
                            swap_inputs[8] = conditions.get(c_char, 'All Female')

                        # 3. Crop (Check 2nd char)
                        model_start = 1
                        if len(conf) > 1:
                            c_char = conf[1].lower()
                            if c_char in crops:
                                idx_crop, val_crop = crops[c_char]
                                swap_inputs[idx_crop] = val_crop
                                model_start = 2
                        
                        # 4. Model
                        if conf_idx in wildcard_indices:
                            model = perm[wildcard_counter]
                            wildcard_counter += 1
                        else:
                            model = conf[model_start:]
                        # --- PARSING END ---

                        # Setup Inputs
                        source_img_candidates = glob.glob(os.path.join(src_root, f"m\\{model}.*"))                
                        if not source_img_candidates:
                            print(f">> ERR: No source image for model {model}")
                            break
                        
                        swap_inputs[4] = source_img_candidates[0]
                        
                        if swap_inputs[0] == "Video":
                            swap_inputs[2] = current_img
                        else:
                            swap_inputs[1] = current_img

                        swap_inputs[6] = f"{swap_inputs[6]}-{model}{final_tag}"
                        
                        print(f"CHAIN: {perm_idx+1}/{len(permutations)} | STEP: {conf_idx+1}/{len(confs)} | {swap_inputs[8]} -> {model}")

                        # Run Process
                        global OUTPUT_FILE
                        for update in process(*swap_inputs): pass 
                        
                        if OUTPUT_FILE and os.path.exists(OUTPUT_FILE):
                            current_img = OUTPUT_FILE
                        else:
                            print("Chain broken: No output file.")
                            break

                    # Restore Original Crops for next image/perm
                    swap_inputs[20:24] = temp_crop_settings
                    
                    yield f"{log_text}\n\n{progress_text}: Saved {os.path.basename(current_img)}"

            if swap_inputs[27]: delete_files_on_dir(swap_inputs[5])
        
        if swap_inputs[28]: move_folder(scene_path, os.path.join(bin_root, scene_name))

    log_text += log_print(f"<<<<< FINISHED BATCH PROCESS {datetime.datetime.now().strftime('%H:%M:%S, %d-%m-%Y')}<<<<<")
    yield log_text
              
## ------------------------------ GRADIO GUI ------------------------------

css = """
footer{display:none !important}
"""

print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 🛠️ Building Gradio Interface...")
with gr.Blocks(css=css) as interface:
    gr.Markdown("## FS 1.0")
    with gr.Row():
        with gr.Row():
            with gr.Column(scale=0.4):

                with gr.Group():
                    input_type = gr.Radio(
                        ["Image", "Video"],
                        label="Target Type",
                        value="Image",
                    )

                    with gr.Group(visible=True) as input_image_group:
                        image_input = gr.File(label="Target Image")#, file_types=["image"])#gr.Image(label="Target Image", interactive=True, type="filepath")

                    with gr.Group(visible=False) as input_video_group:
                        vid_widget = gr.Video if USE_COLAB else gr.Text
                        video_input = gr.File(label="Target Video")#gr.Video(label="Target Video", interactive=True)
                        with gr.Accordion("Trim video", open=False):
                            with gr.Column():
                                with gr.Row():
                                    set_slider_range_btn = gr.Button(
                                        "Set frame range", interactive=True
                                    )
                                    show_trim_preview_btn = gr.Checkbox(
                                        label="Show frame when slider change",
                                        value=True,
                                        interactive=True,
                                    )

                                video_fps = gr.Number(
                                    value=30,
                                    interactive=False,
                                    label="Fps",
                                    visible=False,
                                )
                                start_frame = gr.Slider(
                                    minimum=0,
                                    maximum=1,
                                    value=0,
                                    step=1,
                                    interactive=True,
                                    label="Start Frame",
                                    info="",
                                )
                                end_frame = gr.Slider(
                                    minimum=0,
                                    maximum=1,
                                    value=1,
                                    step=1,
                                    interactive=True,
                                    label="End Frame",
                                    info="",
                                )
                            trim_and_reload_btn = gr.Button(
                                "Trim and Reload", interactive=True
                            )
                        with gr.Row():
                            batch_seconds = gr.Number(label="Batch Size (Seconds)", value=60, precision=0, minimum=1, interactive=True)
                            batch_info_label = gr.Text(label="Batch Calculation", value="Load a video...", interactive=False)
                    with gr.Group(visible=False) as input_directory_group:
                        direc_input = gr.Text(label="Path", interactive=True)		
		
                source_image_input = gr.File(label="Source face", file_types=[".png", ".jpg", ".jpeg", ".webp", ".bmp"])#gr.Image(label="Source face", type="filepath", interactive=True)

                with gr.Group(visible=False) as specific_face:
                    for i in range(NUM_OF_SRC_SPECIFIC):
                        idx = i + 1
                        code = "\n"
                        code += f"with gr.Tab(label='({idx})'):"
                        code += "\n\twith gr.Row():"
                        code += f"\n\t\tsrc{idx} = gr.Image(interactive=True, type='numpy', label='Source Face {idx}')"
                        code += f"\n\t\ttrg{idx} = gr.Image(interactive=True, type='numpy', label='Specific Face {idx}')"
                        exec(code)

                    distance_slider = gr.Slider(
                        minimum=0,
                        maximum=2,
                        value=0.6,
                        interactive=True,
                        label="Distance",
                        info="Lower distance is more similar and higher distance is less similar to the target face.",
                    )

                with gr.Tab("Swap Condition"):
                    swap_option = gr.Dropdown(
                        swap_options_list,
                        info="Choose which face or faces in the target image to swap.",
                        multiselect=False,
                        show_label=False,
                        value=swap_options_list[0],
                        interactive=True,
                    )
                    age = gr.Number(
                        value=25, label="Value", interactive=True, visible=False
                    )

                with gr.Tab("Detection Settings"):
                    detect_condition_dropdown = gr.Dropdown(
                        detect_conditions,
                        label="Condition",
                        value=DETECT_CONDITION,
                        interactive=True,
                        info="This condition is only used when multiple faces are detected on source or specific image.",
                    )
                    detection_size = gr.Number(
                        label="Detection Size", value=DETECT_SIZE, interactive=True
                    )
                    detection_threshold = gr.Number(
                        label="Detection Threshold",
                        value=DETECT_THRESH,
                        interactive=True,
                    )
                    apply_detection_settings = gr.Button("Apply settings")

                with gr.Tab("Output Settings"):
                    output_directory = gr.Text(label="Output Directory",value=DEF_OUTPUT_PATH+'\\res', interactive=True)
                    output_name = gr.Text(label="Output Name", value="Result", interactive=True)
                    source_directory = gr.Text(label="Source directory", value=DEF_SRC_PATH+'\\src', interactive=True)
                    bin_directory = gr.Text(label="Bin directory", value=DEF_OUTPUT_PATH+'\\bin', interactive=True)
                    keep_output_sequence = gr.Checkbox(label="Add timestamp", value=True, interactive=True)
                    delete_temp_files = gr.Checkbox(label="Delete temp files", value=True, interactive=True)
                    move_source_files = gr.Checkbox(label="Move source files to bin", value=True, interactive=True)
                    show_output = gr.Checkbox(label="Show output image", value=False, interactive=True)

                with gr.Tab("Other Settings"):
                    face_scale = gr.Slider(
                        label="Face Scale",
                        minimum=0,
                        maximum=2,
                        value=1,
                        interactive=True,
                    )

                    face_enhancer_name = gr.Dropdown(
                        FACE_ENHANCER_LIST, label="Face Enhancer", value="NONE", multiselect=False, interactive=True
                    )

                    with gr.Accordion("Advanced Mask", open=False):
                        enable_face_parser_mask = gr.Checkbox(
                            label="Enable Face Parsing",
                            value=False,
                            interactive=True,
                        )

                        mask_include = gr.Dropdown(
                            mask_regions.keys(),
                            value=MASK_INCLUDE,
                            multiselect=True,
                            label="Include",
                            interactive=True,
                        )
                        mask_soft_kernel = gr.Number(
                            label="Soft Erode Kernel",
                            value=MASK_SOFT_KERNEL,
                            minimum=3,
                            interactive=True,
                            visible = False
                        )
                        mask_soft_iterations = gr.Number(
                            label="Soft Erode Iterations",
                            value=MASK_SOFT_ITERATIONS,
                            minimum=0,
                            interactive=True,

                        )


                    with gr.Accordion("Crop Mask", open=False):
                        crop_top = gr.Slider(label="Top", minimum=0, maximum=511, value=0, step=1, interactive=True)
                        crop_bott = gr.Slider(label="Bottom", minimum=0, maximum=511, value=511, step=1, interactive=True)
                        crop_left = gr.Slider(label="Left", minimum=0, maximum=511, value=0, step=1, interactive=True)
                        crop_right = gr.Slider(label="Right", minimum=0, maximum=511, value=511, step=1, interactive=True)


                    erode_amount = gr.Slider(
                            label="Mask Erode",
                            minimum=0,
                            maximum=1,
                            value=MASK_ERODE_AMOUNT,
                            step=0.05,
                            interactive=True,
                        )

                    blur_amount = gr.Slider(
                            label="Mask Blur",
                            minimum=0,
                            maximum=1,
                            value=MASK_BLUR_AMOUNT,
                            step=0.05,
                            interactive=True,
                        )

                    enable_laplacian_blend = gr.Checkbox(
                        label="Laplacian Blending",
                        value=True,
                        interactive=True,
                    )

            with gr.Column(scale=0.6):
                info = gr.Markdown(value="...",min_height=400)

                with gr.Row():
                    swap_button = gr.Button("Swap", variant="primary")
                    batch_swap_button = gr.Button("Batch Swap", variant="secondary")
                    test_button = gr.Button("test", variant="secondary")
                    cancel_button = gr.Button("Cancel")

                preview_image = gr.Image(label="Output", interactive=False)
                preview_video = gr.Video(
                    label="Output", interactive=False, visible=False
                )

                with gr.Row():
                    output_directory_button = gr.Button(
                        "💚", interactive=False, visible=False
                    )
                    output_video_button = gr.Button(
                        "💘", interactive=False, visible=False
                    )
    gr.Markdown("[condition][crops][model]<br>conditions = '0': 'All Female', '1': 'All Male', 'l': 'Left Most', 'r': 'Right Most', 'u': 'Top Most', 'd': 'Bottom Most', 'm': 'Middle', 'b': 'Biggest', 's': 'Smallest' | crops: t,b,l,r | model: 'Manual': skip folder, [blank]: permutation all")

    ## ------------------------------ GRADIO EVENTS ------------------------------

    # Eventos de cálculo de Batch
    batch_seconds.change(
        fn=update_batch_info,
        inputs=[video_input, batch_seconds],
        outputs=[batch_info_label]
    )
    video_input.change(
        fn=update_batch_info,
        inputs=[video_input, batch_seconds],
        outputs=[batch_info_label]
    )

    set_slider_range_event = set_slider_range_btn.click(
        video_changed,
        inputs=[video_input],
        outputs=[start_frame, end_frame, video_fps],
    )

    trim_and_reload_event = trim_and_reload_btn.click(
        fn=trim_and_reload,
        inputs=[video_input, output_directory, output_name, start_frame, end_frame],
        outputs=[video_input, info],
    )

    start_frame_event = start_frame.release(
        fn=slider_changed,
        inputs=[show_trim_preview_btn, video_input, start_frame],
        outputs=[preview_image, preview_video],
        show_progress=True,
    )

    end_frame_event = end_frame.release(
        fn=slider_changed,
        inputs=[show_trim_preview_btn, video_input, end_frame],
        outputs=[preview_image, preview_video],
        show_progress=True,
    )

    input_type.change(
        update_radio,
        inputs=[input_type],
        outputs=[input_image_group, input_video_group, input_directory_group],
    )
    swap_option.change(
        swap_option_changed,
        inputs=[swap_option],
        outputs=[age, specific_face, source_image_input],
    )

    apply_detection_settings.click(
        analyse_settings_changed,
        inputs=[detect_condition_dropdown, detection_size, detection_threshold],
        outputs=[info],
    )

    src_specific_inputs = []
    gen_variable_txt = ",".join(
        [f"src{i+1}" for i in range(NUM_OF_SRC_SPECIFIC)]
        + [f"trg{i+1}" for i in range(NUM_OF_SRC_SPECIFIC)]
    )
    exec(f"src_specific_inputs = ({gen_variable_txt})")
    swap_inputs = [
        input_type,
        image_input,
        video_input,
        direc_input,
        source_image_input,
        output_directory,
        output_name,
        keep_output_sequence,
        swap_option,
        age,
        distance_slider,
        face_enhancer_name,
        enable_face_parser_mask,
        mask_include,
        mask_soft_kernel,
        mask_soft_iterations,
        blur_amount,
        erode_amount,
        face_scale,
        enable_laplacian_blend,
        crop_top,
        crop_bott,
        crop_left,
        crop_right,
        show_output,
        source_directory,
        bin_directory,
        delete_temp_files,
        move_source_files,
        batch_seconds,
        *src_specific_inputs,
    ]

    swap_outputs = [
        info,
        preview_image,
        output_directory_button,
        output_video_button,
        preview_video,
    ]

    swap_event = swap_button.click(
        fn=process, inputs=swap_inputs, outputs=swap_outputs, show_progress=True
    )
    batch_swap_event = batch_swap_button.click(
        fn=batch_process, inputs=swap_inputs, outputs=[info], show_progress=True
    )
    test_event= test_button.click(
        fn=test, inputs=swap_inputs, outputs=[info], show_progress=True
    )
    
    cancel_button.click(
        fn=stop_running,
        inputs=None,
        outputs=[info],
        cancels=[
            swap_event,
            batch_swap_event,
            trim_and_reload_event,
            set_slider_range_event,
            start_frame_event,
            end_frame_event,
        ],
        show_progress=True,
        
    )
    output_directory_button.click(
        lambda: open_directory(path=WORKSPACE), inputs=None, outputs=None
    )
    output_video_button.click(
        lambda: open_directory(path=OUTPUT_FILE), inputs=None, outputs=None
    )

if __name__ == "__main__":
    if USE_COLAB:
        print("Running in colab mode")
    
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 🚀 Starting Web Server. Please wait for the URL...")
        
interface.launch(share=USE_COLAB, max_threads=10)