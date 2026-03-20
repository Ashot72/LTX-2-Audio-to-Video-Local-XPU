"""Configuration: paths, settings, and environment flags."""
import os
import argparse
from pathlib import Path

_BASE = str(Path(__file__).resolve().parent)

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", action="store_true", help="Force CPU mode (no GPU/XPU)")
_args = parser.parse_args()
FORCE_CPU = _args.cpu

# --- Model paths ---
MODEL_PATH = os.path.join(_BASE, "models", "ltx-2-19b-distilled-fp8.safetensors")
LTX2_COMPONENTS = os.path.join(_BASE, "models", "ltx2_components")

# Gemma text encoder (local, in models folder)
GEMMA_PATH = os.path.join(_BASE, "models", "gemma-3-12b-it-qat-q4_0-unquantized")

# --- Inputs and outputs ---
INPUT_IMAGE = os.path.join(_BASE, "inputs", "singer.png")
INPUT_AUDIO = os.path.join(_BASE, "inputs", "track.mp3")
TEMP_DIR = os.path.join(_BASE, "temp_render")
FINAL_OUTPUT = os.path.join(_BASE, "final_music_video.mp4")

# --- LTX-2 ---
LTX2_TEMPORAL_RATIO = 8
