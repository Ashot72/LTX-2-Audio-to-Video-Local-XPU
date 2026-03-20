"""Load LTX-2 Audio-to-Video pipeline with device/offload setup."""
import json
import os
import torch

from diffusers import AutoencoderKLLTX2Video, AutoencoderKLLTX2Audio
from diffusers.models.transformers import LTX2VideoTransformer3DModel
from diffusers.pipelines.ltx2 import LTX2TextConnectors, LTX2Vocoder
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from transformers import Gemma3ForConditionalGeneration, AutoTokenizer, BitsAndBytesConfig

try:
    from pipelines.ltx2_audio_to_video import LTX2AudioToVideoPipeline
except ImportError:
    LTX2AudioToVideoPipeline = None

import config
import utils


def load_pipeline():
    """Loads the AI models. Gemma 3 12B (3840-dim) in 4-bit for memory."""
    # Detect device early: text encoder must match pipeline dtype.
    # Float32 when: (a) no GPU, or (b) --cpu forced. Float16 for CUDA and XPU (testing XPU fp16).
    has_cuda_or_xpu = torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available())
    gemma_dtype = torch.float32 if (config.FORCE_CPU or not has_cuda_or_xpu) else torch.float16

    print("🧠 Phase 1: Loading Gemma 3 12B (Text Encoder, 3840-dim) in 4-bit...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=gemma_dtype,
        bnb_4bit_quant_type="nf4"
    )
    tokenizer = AutoTokenizer.from_pretrained(config.GEMMA_PATH, use_fast=False, trust_remote_code=True)
    text_encoder = Gemma3ForConditionalGeneration.from_pretrained(
        config.GEMMA_PATH,
        quantization_config=quant_config,
        device_map="cpu",
        torch_dtype=gemma_dtype,
        low_cpu_mem_usage=True,  
    )

    print("🎬 Phase 2: Loading LTX-2 components (vae, audio_vae, connectors, vocoder)...")
    vae = AutoencoderKLLTX2Video.from_pretrained(config.LTX2_COMPONENTS, subfolder="vae", low_cpu_mem_usage=True, torch_dtype=gemma_dtype)
    utils.clear_memory_cache()
    audio_vae = AutoencoderKLLTX2Audio.from_pretrained(config.LTX2_COMPONENTS, subfolder="audio_vae", low_cpu_mem_usage=True, torch_dtype=gemma_dtype)
    utils.clear_memory_cache()
    connectors = LTX2TextConnectors.from_pretrained(config.LTX2_COMPONENTS, subfolder="connectors", low_cpu_mem_usage=True, torch_dtype=gemma_dtype)
    utils.clear_memory_cache()
    vocoder = LTX2Vocoder.from_pretrained(config.LTX2_COMPONENTS, subfolder="vocoder", low_cpu_mem_usage=True, torch_dtype=gemma_dtype)

    # Free memory before loading the large transformer
    utils.clear_memory_cache()

    pipe_dtype = gemma_dtype  # Same as text encoder for consistency

    if LTX2AudioToVideoPipeline is None:
        raise ImportError("LTX2AudioToVideoPipeline not found. Ensure pipelines.ltx2_audio_to_video is available.")
    print("🎬 Phase 3: Loading transformer + scheduler, assembling Audio-to-Video pipeline...")
    scheduler_path = os.path.join(config.LTX2_COMPONENTS, "scheduler", "scheduler_config.json")
    with open(scheduler_path, "r") as f:
        scheduler_config = json.load(f)
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)
    transformer = LTX2VideoTransformer3DModel.from_single_file(
        config.MODEL_PATH,
        config=os.path.join(config.LTX2_COMPONENTS, "transformer"),
        torch_dtype=pipe_dtype,
        low_cpu_mem_usage=True, 
        local_files_only=True,
    )
    pipe = LTX2AudioToVideoPipeline(
        vae=vae,
        audio_vae=audio_vae,
        connectors=connectors,
        vocoder=vocoder,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
        scheduler=scheduler,
    )
    pipe = pipe.to(pipe_dtype)
    utils.clear_memory_cache()

    # Detect device: try XPU first, else CUDA, else CPU
    # Use enable_model_cpu_offload (whole-model) - more compatible with Gemma+diffusers than sequential
    is_cpu = False
    used_accel = False
    target_device = "cpu"
    if config.FORCE_CPU:
        is_cpu = True
        used_accel = True
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        target_device = "xpu"
    elif torch.cuda.is_available():
        target_device = "cuda"

    try:
        if config.FORCE_CPU or target_device == "cpu":
            pipe.enable_model_cpu_offload(device="cpu")
            is_cpu = True
            used_accel = True
            if config.FORCE_CPU:
                print("📍 Device: CPU (--cpu forced)")
            else:
                print("📍 Device: CPU (no GPU)")
        elif target_device == "xpu":
            pipe.enable_model_cpu_offload(device="xpu")
            used_accel = True
            print("📍 Device: GPU (Intel XPU)")
        else:
            pipe.enable_model_cpu_offload()
            used_accel = True
            print("📍 Device: GPU (CUDA offload)")
    except Exception:
        raise
    pipe.vae.enable_tiling()  # Prevents VRAM crash during video saving

    # Log device in use
    try:
        if used_accel and not is_cpu:
            print("📍 Running on: GPU (models offload to GPU during inference)")
        else:
            dev = str(next(pipe.transformer.parameters()).device)
            if "cpu" in dev:
                print("📍 Running on: CPU")
            elif "cuda" in dev or "xpu" in dev:
                print("📍 Running on: GPU")
            else:
                print(f"📍 Running on: {dev}")
    except Exception:
        pass
    return pipe
