import datetime
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏁 ----- START -----")
print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 📃 ----- IMPORTING os, itertools, cv2, glob, time, shutil, argparse, platform, datetime, subprocess, numpy, threading, queue, tdqm, concurrent, json, pickle -----")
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

## ------------------------------ USER ARGS ------------------------------

parser = argparse.ArgumentParser(description="Free Face Swapper")
parser.add_argument("--res", help="Default Output directory. Use 'r' for remote drive.", default=os.getcwd())
parser.add_argument("--src", help="Default Source directory. Use 'r' for remote drive.", default=os.getcwd())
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

    def create_job(self, job_name, total_frames, batch_size):
        jobs = self.load_jobs()
        # Create a unique ID or use the name
        job_id = job_name 
        jobs[job_id] = {
            "status": "PENDING", # PENDING, PROCESSING, COMPLETED, FAILED
            "total_frames": total_frames,
            "batch_size": batch_size,
            "processed_batches": [], # List of batch indices [0, 1, 2...]
            "last_update": str(datetime.datetime.now()),
            "temp_dir": os.path.join(self.output_dir, job_name, "temp")
        }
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

def process_frames_chunk(chunk_paths, source_data, settings, cache_dir):
    """
    Processes a chunk with caching enabled (Read-only for stability).
    """
    global FACE_ANALYSER, FACE_SWAPPER, FACE_ENHANCER, FACE_PARSER, BATCH_SIZE, device
    from face_analyser import analyse_face 
    
    # Unpack Settings
    (condition, detect_condition, detect_size, detect_thresh, face_scale, 
     face_enhancer_name, enable_face_parser, mask_includes, mask_soft_iterations,
     enable_laplacian_blend, crop_mask, blur_amount, erode_amount) = settings

    # 1. ANALYSE
    try:
        # A. Get Raw Detections
        # We use the cached analysis if available, otherwise analyze locally
        raw_faces_list = get_cached_analysis(chunk_paths, FACE_ANALYSER, cache_dir)
        
        analysed_targets = []
        num_faces_per_frame = []

        # B. Prepare Source Face
        if isinstance(source_data, tuple) and len(source_data) == 2 and isinstance(source_data[1], int):
             # Standard Mode (Path, Age)
             source_path = source_data[0]
             if os.path.exists(source_path):
                 src_img = cv2.imread(source_path)
                 # Analyze source once
                 src_faces = analyse_face(src_img, FACE_ANALYSER, return_single_face=True)
                 analysed_sources = [src_faces] if src_faces else []
             else:
                 print(f"❌ Source file not found: {source_path}")
                 return False
        else:
             # Specific Mode Placeholder
             print("⚠️ specific face logic partial implementation")
             analysed_sources = [] 

        if not analysed_sources:
             print("❌ No source face detected.")
             return False
        
        source_face = analysed_sources[0]

        # C. Filter Targets
        for i, raw_faces in enumerate(raw_faces_list):
            if not raw_faces:
                analysed_targets.append([])
                num_faces_per_frame.append(0)
                continue
            
            # Filter
            filtered_faces = []
            if condition == 'All Male':
                filtered_faces = [f for f in raw_faces if f.sex == 'M']
            elif condition == 'All Female':
                filtered_faces = [f for f in raw_faces if f.sex == 'F']
            elif condition == 'All Face':
                filtered_faces = raw_faces
            else:
                filtered_faces = raw_faces 

            if not filtered_faces:
                analysed_targets.append([])
                num_faces_per_frame.append(0)
                continue

            # Sort
            if condition == 'Left Most':
                filtered_faces = sorted(filtered_faces, key=lambda f: f.bbox[0])[:1]
            elif condition == 'Right Most':
                filtered_faces = sorted(filtered_faces, key=lambda f: f.bbox[0], reverse=True)[:1]
            elif condition == 'Top Most':
                filtered_faces = sorted(filtered_faces, key=lambda f: f.bbox[1])[:1]
            elif condition == 'Bottom Most':
                filtered_faces = sorted(filtered_faces, key=lambda f: f.bbox[1], reverse=True)[:1]
            elif condition == 'Biggest':
                filtered_faces = sorted(filtered_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)[:1]
            elif condition == 'Smallest':
                filtered_faces = sorted(filtered_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))[:1]
            
            analysed_targets.append(filtered_faces)
            num_faces_per_frame.append(len(filtered_faces))

    except Exception as e:
        print(f"❌ Analysis error in chunk: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 2. SWAP (Using batch_forward)
    preds = []
    matrs = []
    
    # Prepare lists for batch_forward
    flat_targets = []
    flat_sources = []
    flat_frames = []

    for i, frame_path in enumerate(chunk_paths):
        targets = analysed_targets[i]
        if not targets: continue
        
        for t in targets:
            flat_targets.append(t)
            flat_sources.append(source_face)
            flat_frames.append(frame_path)

    # Run Swapper
    if flat_targets:
        try:
            for batch_pred, batch_matr in FACE_SWAPPER.batch_forward(flat_frames, flat_targets, flat_sources):
                preds.extend(batch_pred)
                matrs.extend(batch_matr)
        except Exception as e:
             print(f"❌ Swapper error: {e}")
             return False

    if device == "cuda": torch.cuda.empty_cache()

    # 3. ENHANCE
    if face_enhancer_name != "NONE" and FACE_ENHANCER is not None:
        try:
            enhancer_model, enhancer_model_runner = FACE_ENHANCER
            for idx, pred in enumerate(preds):
                pred = enhancer_model_runner(pred, enhancer_model)
                preds[idx] = cv2.resize(pred, (512, 512))
        except Exception as e:
             print(f"⚠️ Enhancement failed: {e}")
    
    if device == "cuda": torch.cuda.empty_cache()

    # 4. PARSE
    masks = []
    if enable_face_parser and FACE_PARSER is not None:
        try:
            includes = mask_regions_to_list(mask_includes)
            for batch_mask in get_parsed_mask(FACE_PARSER, preds, classes=includes, device=device, batch_size=BATCH_SIZE, softness=int(mask_soft_iterations)):
                masks.append(batch_mask)
            masks = np.concatenate(masks, axis=0) if len(masks) >= 1 else masks
        except Exception as e:
             print(f"⚠️ Parsing failed: {e}")
             masks = [None] * len(preds)
    else:
        masks = [None] * len(preds)

    if device == "cuda": torch.cuda.empty_cache()

    # 5. SPLIT & PASTE
    split_preds = split_list_by_lengths(preds, num_faces_per_frame)
    split_matrs = split_list_by_lengths(matrs, num_faces_per_frame)
    split_masks = split_list_by_lengths(masks, num_faces_per_frame)

    def paste_worker(idx, frame_path):
        try:
            if num_faces_per_frame[idx] == 0:
                return True

            whole_img = cv2.imread(frame_path)
            blend_method = 'laplacian' if enable_laplacian_blend else 'linear'
            
            # Access lists safely
            if idx >= len(split_preds): return True

            frame_preds = split_preds[idx]
            frame_matrs = split_matrs[idx]
            frame_masks = split_masks[idx]

            for p, m, mask in zip(frame_preds, frame_matrs, frame_masks):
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

    ## ------------------------------ VIDEO (BATCH) ------------------------------

    elif input_type == "Video":
        print(f"--- Video Mode (Resumable): {video_path} ---")
        
        # 1. Setup Job Manager & Paths
        job_mgr = JobManager(output_path)
        job_id = output_name  # Use output name as the unique Job ID
        
        # --- FIX: Define Cache Directory HERE (Safe Scope) ---
        analysis_cache_dir = os.path.join(output_path, output_name, "analysis_cache")
        # -----------------------------------------------------

        # 2. Re-construct Data needed for the worker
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

        # 3. Check for Existing Job (Resume Logic)
        job_status = job_mgr.get_job_status(job_id)
        image_sequence = []
        fps = 30.0 
        
        # If a job exists and isn't finished, we RESUME
        if job_status and job_status["status"] != "COMPLETED":
            print(f"⚠️ Found existing job for '{job_id}'. Resuming...")
            yield f"### \n ♻️ Resuming job {job_id}...", *ui_before()
            
            temp_dir = job_status["temp_dir"]
            
            files = glob.glob(os.path.join(temp_dir, "frame_*.jpg"))
            try:
                files.sort(key=lambda f: int(os.path.basename(f).split('_')[1].split('.')[0]))
            except:
                files.sort()
            image_sequence = files
            
            try:
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
            except: pass
            
        else:
            # NEW JOB
            print(f"✨ Starting new job for '{job_id}'...")
            yield f"### \n ⌛ Extracting video frames...", *ui_before()
            
            temp_dir = os.path.join(output_path, output_name, "temp")
            
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            os.makedirs(temp_dir, exist_ok=True)
            
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0: fps = 30.0
            
            curr_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame_path = os.path.join(temp_dir, f"frame_{curr_idx}.jpg")
                cv2.imwrite(frame_path, frame)
                image_sequence.append(frame_path)
                curr_idx += 1
            cap.release()
            
            chunk_limit = int(fps * 60) 
            job_mgr.create_job(job_id, len(image_sequence), chunk_limit)

        # 4. Processing Loop (Chunks)
        status_now = job_mgr.get_job_status(job_id)
        chunk_size = status_now["batch_size"]
        total_frames = len(image_sequence)
        
        chunks = [image_sequence[i:i + chunk_size] for i in range(0, total_frames, chunk_size)]
        
        print(f"📊 Processing {total_frames} frames in {len(chunks)} chunks (Chunk size: {chunk_size}).")

        for i, chunk_paths in tqdm(enumerate(chunks), total=len(chunks), desc="Processing Batches", unit="chunk"):
            if i in status_now["processed_batches"]:
                print(f"⏩ Skipping Batch {i+1}/{len(chunks)} (Already processed)")
                continue

            yield f"### \n ♻️ Processing Batch {i+1}/{len(chunks)}...", *ui_before()
            
            # --- CALL THE WORKER ---
            # Now analysis_cache_dir is definitely defined
            success = process_frames_chunk(chunk_paths, source_data, settings, analysis_cache_dir)
            
            if not success:
                print(f"❌ Batch {i+1} failed.")
                yield f"### \n ❌ Error in Batch {i+1}. Processing stopped.", *ui_before()
                return 
                
            job_mgr.update_batch_complete(job_id, i)
            status_now = job_mgr.get_job_status(job_id)
            
            if show_output and len(chunk_paths) > 0:
                last_frame = cv2.imread(chunk_paths[-1])
                PREVIEW = last_frame[:, :, ::-1]
                yield f"### \n ✅ Batch {i+1} Done.", *ui_before()

        # 5. Merge Sequence
        yield "### \n ⌛ Merging sequence...", *ui_before()
        
        ts = f"_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}" if keep_output_sequence else ""
        output_video_path = os.path.join(output_path, output_name + ts + ".mp4")
        
        try:
            merge_img_sequence_from_ref(video_path, image_sequence, output_video_path)
            job_mgr.complete_job(job_id)
            
            if delete_temp_files:
                 yield "### \n ⌛ Removing temporary files...", *ui_before()
                 shutil.rmtree(temp_dir)
            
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
    
    # Configs
    crops = {"t": (20, 100), "b": (21, 400), "l": (22, 100), "r": (23, 400)}
    conditions = {'0': 'All Female', '1': 'All Male', 'l': 'Left Most', 'r': 'Right Most', 
                  'u': 'Top Most', 'd': 'Bottom Most', 'm': 'Middle', 'b': 'Biggest', 's': 'Smallest'}
    media_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tiff', '.tif', '.heic', '.heif','.mp4')
    
    src_root = swap_inputs[25]
    res_root = swap_inputs[5]
    bin_root = swap_inputs[26]
    swap_inputs = list(swap_inputs)

    swap_inputs[11] = "GFPGAN"
    log_text += log_print(f"ENHANCER: {swap_inputs[11]}")
    yield log_text

    if not os.path.isdir(src_root):
        log_text += log_print(f"SOURCE PATH NOT FOUND: {src_root}")
        yield log_text
        return

    # [NEW] 1. Get all available models from 'm' folder once
    models_dir = os.path.join(src_root, "m")
    if not os.path.isdir(models_dir):
        log_text += log_print(f"MODELS FOLDER NOT FOUND: {models_dir}")
        yield log_text
        return
        
    # Get list of model names without extension (e.g., ['AF', 'FL', 'MM'])
    available_models = []
    for f in glob.glob(os.path.join(models_dir, "*")):
        if os.path.isfile(f):
            name_no_ext = os.path.splitext(os.path.basename(f))[0]
            available_models.append(name_no_ext)
            
    available_models.sort()
    log_text += log_print(f"AVAILABLE MODELS: {available_models}")

    for scene_name in os.listdir(src_root):
        if scene_name == "m":
            continue

        scene_path = os.path.join(src_root, scene_name)
        if not os.path.isdir(scene_path):
            continue

        # Output folder
        swap_inputs[5] = os.path.join(res_root, scene_name)
        os.makedirs(swap_inputs[5], exist_ok=True)
        
        log_text += log_print(f"NEW SCENE: {scene_name}")
        yield log_text

        # Get config subfolders
        subfolders = [f for f in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, f))]
        
        if not subfolders:
            continue
            
        for conf_name in subfolders:
            if conf_name == "Manual": 
                continue

            conf_path = os.path.join(scene_path, conf_name)
            images = [f for f in glob.glob(os.path.join(conf_path, "*")) if f.lower().endswith(media_extensions)]
            
            if not images:
                continue

            log_text += log_print(f"\nPROCESSING FOLDER: {conf_name} ({len(images)} files)")
            yield log_text

            # [NEW] 2. Analyze the folder segments
            confs = conf_name.split('-')
            
            # Identify which slots are "wildcards" (missing model name)
            # Assumption: If length <= 2 (e.g. "00", "r0"), it's a wildcard. 
            # If length > 2 (e.g. "00AF"), it has a fixed model.
            wildcard_indices = [i for i, seg in enumerate(confs) if len(seg) <= 2]
            
            # [NEW] 3. Generate Permutations
            # If we have 2 wildcards, we generate permutations of length 2 from available_models
            if wildcard_indices:
                permutations = list(itertools.permutations(available_models, len(wildcard_indices)))
                log_text += log_print(f"  > Detected {len(wildcard_indices)} wildcard slots. Generating {len(permutations)} combinations.")
            else:
                # If no wildcards, we just run once with an empty tuple (the loops below will use fixed names)
                permutations = [()]

            # Loop through every image in the folder
            for idx, img in enumerate(images, 1):
                progress_text = f"Img {idx}/{len(images)}"
                
                # Loop through every permutation (e.g., Run 1: AF-BV, Run 2: AF-FL...)
                for perm_idx, perm in enumerate(permutations):
                    
                    # Reset inputs for the start of the chain
                    current_img = img
                    swap_inputs[6] = f"{scene_name}" # Reset Output Filename base
                    
                    # Store original config args to restore after the chain
                    temp_swap_inputs = swap_inputs[20:24]

                    # CHAIN PROCESSING: Loop through the segments (e.g., 00 -> r0 -> l0)
                    wildcard_counter = 0
                    
                    for conf_idx, conf in enumerate(confs):
                        final_tag = "_final" if conf_idx == len(confs) - 1 else ""
                        
                        # A. Decode Condition (0, r, l, etc)
                        if (c := conditions.get(conf[0].lower())):
                            swap_inputs[8] = c
                        else: 
                            swap_inputs[8] = 'All Female'

                        # B. Decode Crop (t, b, l, r)
                        if len(conf) > 1 and (c := crops.get(conf[1])):
                            swap_inputs[c[0]] = c[1]
                        
                        # C. Decode Model
                        # Check if this segment was identified as a wildcard
                        if conf_idx in wildcard_indices:
                            # Pull from the current permutation
                            model = perm[wildcard_counter]
                            wildcard_counter += 1
                        else:
                            # Use fixed model name from folder (e.g., "AF" from "00AF")
                            model = conf[2:]

                        # Find the model file
                        source_img_candidates = glob.glob(os.path.join(src_root, f"m\\{model}.*"))                
                        if not source_img_candidates:
                            print(f">> ERR: No source image for model {model}")
                            break # Break the chain if model missing
                        
                        swap_inputs[4] = source_img_candidates[0]
                        
                        # Set input image (First loop = Original, Next loops = Result of previous)
                        if swap_inputs[0] == "Video":
                            swap_inputs[2] = current_img
                        else:
                            swap_inputs[1] = current_img

                        # Append model name to output filename
                        swap_inputs[6] = f"{swap_inputs[6]}-{model}{final_tag}"
                        
                        print(f"CHAIN: {perm_idx+1}/{len(permutations)} | STEP: {conf_idx+1}/{len(confs)} | {swap_inputs[8]} -> {model}")

                        # CALL PROCESS
                        global OUTPUT_FILE
                        # We don't yield here to keep logs clean, or we can yield minimal info
                        for update in process(*swap_inputs):
                             pass 
                        
                        # Set the result of this swap as the input for the next swap in the chain
                        if OUTPUT_FILE and os.path.exists(OUTPUT_FILE):
                            current_img = OUTPUT_FILE
                        else:
                            print("Chain broken: No output file.")
                            break

                    # Restore Crop settings for next run
                    swap_inputs[20:24] = temp_swap_inputs
                    
                    # Log only the final result of the chain
                    yield f"{log_text}\n\n{progress_text}: Saved {os.path.basename(current_img)}"

            # Cleanup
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
        
interface.launch(inbrowser=True, share=USE_COLAB, max_threads=10)