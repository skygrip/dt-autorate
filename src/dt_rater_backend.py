"""
AutoRate - Backend Inference Engine

This module provides a streamlined interface for performing batch image quality 
assessment to be consumed by the Darktable Lua bridge. It leverages the PyIQA 
library to evaluate both technical quality (blur, noise, artifacts) and 
aesthetic appeal (composition, lighting).

The engine is designed for high-throughput GPU inference using mixed-precision 
autocasting and asynchronous data loading.
"""

import argparse
import json
import math
import multiprocessing
import os
import sys
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout

@contextmanager
def suppress_stdout_stderr():
    """A context manager that redirects stdout and stderr to devnull."""
    with open(os.devnull, 'w') as fnull:
        with redirect_stderr(fnull), redirect_stdout(fnull):
            yield

# Suppress specific noisy library-level warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")
warnings.filterwarnings("ignore", message="torch.meshgrid")
warnings.filterwarnings("ignore", category=FutureWarning, module="timm")

import imagehash
import pyiqa
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Resolution-Aware Leveling & Calibration Mapping
# These constants define the 'Active Range' for each model at 1200px.
# 'min' and 'max' represent the observed real-world bounds of the raw scores.
# 'mid' and 'stretch' control the sigmoid-based contrast enhancement of the final rating.
CALIBRATION_GATE = {
    "liqe":  {"min": 0.1,  "max": 0.99, "mid": 0.5, "stretch": 4.0},
    "topiq": {"min": 0.30, "max": 0.53, "mid": 0.5, "stretch": 4.0}
}


class SimpleBatchDataset(Dataset):
    """
    Asynchronous data loader for batches of image files.
    
    Handles the transition from disk files to normalized RGB tensors suitable 
    for PyTorch inference models.
    """

    def __init__(self, img_paths, target_size=1024):
        """
        Initializes the dataset with file paths and target dimensions.
        """
        self.img_paths = img_paths
        self.target_size = target_size
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        """
        Returns the total volume of images to be processed.
        """
        return len(self.img_paths)

    def __getitem__(self, idx):
        """
        Loads and transforms a single image for the batch.
        
        Handles non-square images by performing an aspect-preserving resize 
        to the target size on the longest dimension. This ensures the AI model 
        sees the full composition at the correct scale without distortion 
        or artificial padding.
        """
        path = self.img_paths[idx]
        try:
            with Image.open(path) as img:
                img_rgb = img.convert('RGB')
                
                # Check if resize is needed
                w, h = img_rgb.size
                max_dim = max(w, h)
                
                # Aspect-preserving resize (No letterboxing)
                if max_dim != self.target_size:
                    scale = self.target_size / max_dim
                    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
                    img_rgb = img_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
                
                # Calculate hashes while in memory (using 64x64 thumbnail to avoid redundant downscales)
                thumb = img_rgb.resize((64, 64), Image.Resampling.BILINEAR)
                phash = str(imagehash.phash(thumb))
                dhash = str(imagehash.dhash(thumb))

                tensor = self.to_tensor(img_rgb)
            return tensor, path, phash, dhash, False
        except Exception as e:
            # Return failure metadata to allow the batch loop to skip this entry
            print(f"    [!] Error processing {os.path.basename(path)}: {e}", file=sys.stderr)
            return torch.zeros(3, self.target_size, self.target_size), path, "0", "0", True


def leveled_sigmoid(score, min_b, max_b, mid, stretch):
    """
    Apply a two-stage calibration to a raw 0.0-1.0 score.
    
    The process first performs linear leveling to map the model's active range
    to a standard [0, 1] space, followed by a sigmoid stretch to enhance 
    visual separation between 'Masterpieces' and 'Usable' images.
    
    Args:
        score: The raw normalized score from the model.
        min_b: The observed lower bound of useful data.
        max_b: The observed upper bound of useful data.
        mid: The center point for the sigmoid stretch.
        stretch: The aggressiveness factor of the sigmoid curve.
        
    Returns:
        A calibrated 0.0-1.0 score ready for star conversion.
    """
    # Stage 1: Linear Leveling (Clamping for stability)
    denom = max_b - min_b
    if denom == 0: return 0.5
    
    leveled = (score - min_b) / denom
    leveled = max(0.0, min(1.0, leveled))
    
    # Stage 2: Smooth Sigmoid Stretching
    return 1 / (1 + math.exp(-stretch * (leveled - mid)))


def calculate_stars(score):
    """
    Converts a normalized 0.0-1.0 score into a strict 1-5 star rating.
    
    Guarantees every evaluated photo receives at least 1 star so that
    poorly rated images are clearly distinguished from unrated photos
    (0 stars) in Darktable.
    """
    if score >= 0.78: return 5
    if score >= 0.65: return 4
    if score >= 0.45: return 3
    if score >= 0.25: return 2
    return 1


def draw_progress_bar(current, total, bar_length=40):
    """
    Renders an ASCII progress bar. Uses in-place updates (\r) only if 
    the output stream is a real terminal.
    """
    fraction = current / total
    arrow = int(fraction * bar_length) * '#'
    padding = (bar_length - len(arrow)) * '-'
    
    line = f"  [Progress]: [{arrow}{padding}] {int(fraction*100):>3}%"
    
    if sys.stderr.isatty():
        # Use carriage return for in-place updates in interactive shells
        ending = '\n' if current == total else ''
        print(f"\r{line} ", end=ending, file=sys.stderr, flush=True)
    else:
        # Avoid flooding non-TTY logs by only printing major increments
        if current == 1 or current == total or (current % max(1, (total // 10)) == 0):
            print(line, file=sys.stderr, flush=True)


def get_device():
    """
    Selects the optimal computation device for tensor math.
    
    Performs a runtime sanity check on CUDA to ensure kernels can execute.
    Falls back to CPU if PyTorch CUDA capability mismatch occurs.
    """
    if torch.cuda.is_available():
        try:
            t = torch.zeros(1, device="cuda")
            del t
            return torch.device("cuda")
        except Exception as e:
            print(f"[!] Warning: CUDA available but failed execution test ({e}). Falling back to CPU.", file=sys.stderr)
    return torch.device("cpu")


def main():
    """
    Coordinates the batch inference pipeline.
    
    Supported CLI Modes:
    * Folder Mode: autorate.py <FOLDER> --out_json <FILE>
    * List Mode:   autorate.py --json <LIST> --out_json <FILE>
    """
    if sys.platform == "win32":
        # Ensure the terminal can handle the star emojis and other unicode output
        sys.stdout.reconfigure(encoding='utf-8')
        
    parser = argparse.ArgumentParser(description="AutoRate - Quality Assessment Backend")
    parser.add_argument("input_path", nargs="*", help="File or folder path to analyze")
    parser.add_argument("--json", help="Path to a JSON file containing an image path list")
    parser.add_argument("--out_json", required=True, help="Destination path for curation results")
    parser.add_argument("-r", "--recursive", action="store_true", help="Search subdirectories recursively")
    parser.add_argument("--balance", type=float, default=0.6, help="Ratio between Technical (1.0) and Artistic (0.0) merit")
    parser.add_argument("--workers", type=int, default=0, help="Parallel image loading threads (0 for single-threaded)")
    args = parser.parse_args()

    # Manual validation for mutually exclusive inputs
    # Boolean XOR ensures exactly one of input_path or --json is provided
    if not (bool(args.input_path) ^ bool(args.json)):
        parser.error("Must provide either positional input_path (folder/files) OR --json (list), but not both.")

    # Determine input sources based on provided arguments
    img_paths = []
    output_path = args.out_json
    num_workers = args.workers

    if args.input_path:
        for path_item in args.input_path:
            if os.path.isdir(path_item):
                valid_exts = ('.jpg', '.jpeg', '.png', '.webp', '.tiff')
                if args.recursive:
                    for root, _, files in os.walk(path_item):
                        for f in files:
                            if f.lower().endswith(valid_exts):
                                img_paths.append(os.path.join(root, f))
                else:
                    for f in os.listdir(path_item):
                        if f.lower().endswith(valid_exts):
                            img_paths.append(os.path.join(path_item, f))
            elif os.path.isfile(path_item):
                img_paths.append(path_item)
    elif args.json:
        try:
            with open(args.json, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            if isinstance(raw_data, dict):
                # If input is a results JSON, extract the full paths
                img_paths = [v["full_path"] for v in raw_data.values() if "full_path" in v]
            else:
                # Regular list of paths (Darktable mode)
                img_paths = raw_data
        except Exception as e:
            print(f"Error reading JSON input: {e}", file=sys.stderr)
            with open(output_path, 'w', encoding='utf-8') as out_f:
                json.dump({}, out_f)
            return

    if not img_paths:
        print("No valid images found for assessment", file=sys.stderr)
        with open(output_path, 'w', encoding='utf-8') as out_f:
            json.dump({}, out_f)
        return

    # Detect if running in a "frozen" environment
    is_frozen = getattr(sys, "frozen", False)
    
    # Select the optimal computation device for tensor math
    device = get_device()
    
    # Configure CPU thread utilization
    if device.type == 'cpu':
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    else:
        torch.set_num_threads(1)
    
    # System initialization summary
    # Assessment logic pins to 1200px for consistency
    resize_dim = 1200
    
    print(f"\n--- AutoRate System ---", file=sys.stderr)
    print(f" * Input:   {len(img_paths)} images found", file=sys.stderr)
    print(f" * Target:  {resize_dim}px (Pinned Baseline)", file=sys.stderr)
    print(f" * Device:  {device.type.upper()}", file=sys.stderr)
    print(f" * Threads: {num_workers} Workers {'(Single-threaded mode)' if num_workers == 0 else ''}", file=sys.stderr)
    print(f" * Balance: {args.balance * 100:.0f}% LIQE / {(1.0 - args.balance) * 100:.0f}% TOPIQ_IAA", file=sys.stderr)
    print(f" * Engine:  PyIQA (liqe + topiq_iaa)\n", file=sys.stderr)

    # Load high-level assessment metrics into memory
    print("Loading models (LIQE + TOPIQ)...", file=sys.stderr)
    try:
        with suppress_stdout_stderr():
            # Initializing neural models... this may take several seconds on cold start.
            model_liqe = pyiqa.create_metric('liqe', device=device)
            model_topiq_iaa = pyiqa.create_metric('topiq_iaa', device=device)
            model_liqe.eval()
            model_topiq_iaa.eval()
        
        # Clear CUDA memory if device is CUDA
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print("Models initialized successfully. Entering inference loop.\n", file=sys.stderr)
    except Exception as e:
        if device.type == 'cuda':
            print(f"[!] CUDA initialization failed ({e}). Falling back to CPU...", file=sys.stderr)
            device = torch.device('cpu')
            try:
                with suppress_stdout_stderr():
                    model_liqe = pyiqa.create_metric('liqe', device=device)
                    model_topiq_iaa = pyiqa.create_metric('topiq_iaa', device=device)
                    model_liqe.eval()
                    model_topiq_iaa.eval()
                print("Models initialized successfully on CPU fallback.\n", file=sys.stderr)
            except Exception as e_cpu:
                print(f"[!] Failed to load quality models on CPU: {e_cpu}", file=sys.stderr)
                with open(output_path, 'w', encoding='utf-8') as out_f:
                    json.dump({}, out_f)
                return
        else:
            print(f"[!] Failed to load quality models: {e}", file=sys.stderr)
            with open(output_path, 'w', encoding='utf-8') as out_f:
                json.dump({}, out_f)
            return

    # Force batch size to 1 to support mixed aspect ratios in the same feed
    dataset = SimpleBatchDataset(img_paths, target_size=resize_dim)
    loader = DataLoader(
        dataset, 
        batch_size=1, 
        num_workers=num_workers, 
        pin_memory=(device.type == 'cuda')
    )

    results = {}
    num_batches = len(loader)

    with torch.inference_mode():
        for b_idx, (imgs, paths, p_hashes, d_hashes, errors) in enumerate(loader):
            # Display live-updating progress bar
            draw_progress_bar(b_idx + 1, num_batches)
            
            # Filter out entries that failed to load into memory
            mask = ~errors
            if not mask.any():
                continue

            # Transfer valid batch tensors to the target device
            imgs_gpu = imgs[mask].to(device, non_blocking=(device.type == 'cuda'))

            # Perform inference
            if device.type == 'cuda':
                with torch.amp.autocast(device_type='cuda', enabled=True):
                    raw_liqe = model_liqe(imgs_gpu)
                    raw_topiq_iaa = model_topiq_iaa(imgs_gpu)
            else:
                raw_liqe = model_liqe(imgs_gpu)
                raw_topiq_iaa = model_topiq_iaa(imgs_gpu)

            # Flatten output scores and map them to their respective filenames
            for i, idx in enumerate(torch.where(mask)[0]):
                path = paths[idx]
                phash = p_hashes[idx]
                dhash = d_hashes[idx]
                
                # Normalize using official model ranges (LIQE: 1-5, TOPIQ: 1-10)
                raw_l = (raw_liqe[i].item() - 1.0) / 4.0
                raw_t = (raw_topiq_iaa[i].item() - 1.0) / 9.0

                l_score = leveled_sigmoid(raw_l, CALIBRATION_GATE["liqe"]["min"], CALIBRATION_GATE["liqe"]["max"], CALIBRATION_GATE["liqe"]["mid"], CALIBRATION_GATE["liqe"]["stretch"])
                t_score = leveled_sigmoid(raw_t, CALIBRATION_GATE["topiq"]["min"], CALIBRATION_GATE["topiq"]["max"], CALIBRATION_GATE["topiq"]["mid"], CALIBRATION_GATE["topiq"]["stretch"])
                
                # Combined weighted score (LIQE weight + TOPIQ_IAA weight)
                w_avg = (l_score * args.balance) + (t_score * (1.0 - args.balance))
                w_avg_rounded = round(w_avg, 2)

                # Store metadata using filename (or path if collision occurs) as unique key
                res_key = os.path.basename(path)
                if res_key in results:
                    res_key = path

                results[res_key] = {
                    "full_path": path,
                    "phash": phash,
                    "dhash": dhash,
                    "liqe_score": round(l_score, 4),
                    "topiq_iaa": round(t_score, 4),
                    "score": w_avg_rounded,
                    "rating": calculate_stars(w_avg_rounded),
                    "raw_liqe": round(raw_l, 4),
                    "raw_topiq_iaa": round(raw_t, 4)
                }

    # Calculate statistics for the Executive Summary
    total_images = len(results)
    avg_score = sum(r["score"] for r in results.values()) / total_images if total_images > 0 else 0
    min_score = min(r["score"] for r in results.values()) if total_images > 0 else 0
    max_score = max(r["score"] for r in results.values()) if total_images > 0 else 0
    
    print("\n" + "="*50, file=sys.stderr)
    print(f"AutoRate Summary:", file=sys.stderr)
    print(f" * Processed:    {total_images} images", file=sys.stderr)
    print(f" * Min Quality:  {min_score:.2f}", file=sys.stderr)
    print(f" * Max Quality:  {max_score:.2f}", file=sys.stderr)
    print(f" * Mean Quality: {avg_score:.2f}", file=sys.stderr)
    print("="*50 + "\n", file=sys.stderr)

    # PERSIST results to the output destination
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"Results persisted to: {output_path}", file=sys.stderr)
    except Exception as e:
        print(f"Error persisting results: {e}", file=sys.stderr)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
