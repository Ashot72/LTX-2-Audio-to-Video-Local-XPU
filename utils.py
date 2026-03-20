"""Audio loading, memory management, and LTX-2 frame utilities."""
import os
import gc
import subprocess
import numpy as np
import torch

from config import LTX2_TEMPORAL_RATIO


def ltx2_valid_frames(duration_s: float, frame_rate: float = 24.0) -> int:
    """Return valid num_frames for LTX-2: (n-1) % 8 == 0. Min 9."""
    raw = int(duration_s * frame_rate) + 1
    n = ((raw - 2) // LTX2_TEMPORAL_RATIO + 1) * LTX2_TEMPORAL_RATIO + 1
    return max(n, 9)


def get_ffmpeg_exe() -> str:
    """Return ffmpeg executable from imageio-ffmpeg (bundled)."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe:
            return exe
    except ImportError:
        raise RuntimeError(
            "imageio-ffmpeg not found. Install it: pip install imageio-ffmpeg"
        ) from None
    raise RuntimeError("imageio-ffmpeg could not provide ffmpeg executable")


def load_audio_segment(path: str, t_start: float, t_end: float, sample_rate: int = 16000) -> torch.Tensor:
    """Load only [t_start, t_end] via imageio-ffmpeg. Minimal RAM (chunk only). Returns [1, samples] mono float."""
    duration = t_end - t_start
    if duration <= 0:
        return torch.zeros(1, 1)
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(t_start), "-i", path, "-t", str(duration),
        "-acodec", "pcm_s16le", "-ar", str(sample_rate), "-ac", "1", "-f", "s16le", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True, timeout=60)
        data = np.frombuffer(proc.stdout, dtype=np.int16)
        return torch.from_numpy(data.astype(np.float32) / 32768.0).unsqueeze(0)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        raise RuntimeError(
            f"FFmpeg failed to extract audio from {path}. "
            f"Ensure imageio-ffmpeg is installed: pip install imageio-ffmpeg"
        ) from e


def clear_memory_cache():
    """Free memory: gc + CUDA/XPU cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
    except Exception:
        pass
