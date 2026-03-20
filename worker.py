"""LTX-2 music video generator: image + audio track -> video."""
import os
import gc
import shutil
import math

import torch
import numpy as np
from PIL import Image
from diffusers.pipelines.ltx2.export_utils import encode_video
from diffusers.utils import load_image
from moviepy.editor import VideoFileClip, concatenate_videoclips, AudioFileClip

from config import (
    FORCE_CPU,
    INPUT_IMAGE,
    INPUT_AUDIO,
    TEMP_DIR,
    FINAL_OUTPUT,
    MODEL_PATH,
    LTX2_COMPONENTS,
)
from utils import (
    ltx2_valid_frames,
    load_audio_segment,
    clear_memory_cache,
)
from pipeline_loader import load_pipeline


def generate_video(pipe, total_duration_seconds):
    """Generates the video in chunks and stitches them."""
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR, exist_ok=True)

    # Distilled model only: 8 steps
    # Two cases: CPU or GPU (single preset based on your RAM)
    if FORCE_CPU:
        width, height = 384, 384
        chunk_duration = 3.0
        num_frames = 73  # 3s at 24fps, (n-1)%8==0
        num_inference_steps = 8
        video_chunks_number = 4
        print("⚡ Distilled + CPU: 384x384, 3s chunks, 73 frames, 8 steps")
    else:
        # GPU: preset for ~25GB VRAM (e.g. Arc)
        width, height = 320, 320
        chunk_duration = 2.0
        num_frames = 49  # 2s at 24fps, (n-1)%8==0
        num_inference_steps = 8
        video_chunks_number = 8
        print("⚡ Distilled + GPU: 320x320, 2s chunks, 49 frames, 8 steps")

    # Load initial image for first chunk; subsequent chunks use last frame of prior chunk
    current_image = load_image(INPUT_IMAGE)
    chunk_paths = []
    frame_rate = 24.0
    num_chunks = max(1, math.ceil(total_duration_seconds / chunk_duration))

    print(f"🚀 Starting render: {num_chunks} chunks total (~{total_duration_seconds}s)")
    print("🎵 Audio conditioning: passing your audio track into generation")

    for i in range(num_chunks):
        print(f"\n🎥 Rendering Chunk {i+1}/{num_chunks}...")
        gc.collect()
        clear_memory_cache()
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()

        # Extract audio for this chunk: on-demand (no full file in RAM), pass as tensor (no disk I/O)
        t_start = i * chunk_duration
        t_end = min((i + 1) * chunk_duration, total_duration_seconds)
        chunk_audio = load_audio_segment(INPUT_AUDIO, t_start, t_end, 16000)

        # Last chunk may be shorter: use valid frame count for actual duration
        chunk_dur = t_end - t_start
        chunk_num_frames = ltx2_valid_frames(chunk_dur, frame_rate)

        pipe_kwargs = dict(
            image=current_image,
            prompt="A realistic person singing with high emotion, 4k, cinematic lighting, realistic skin",
            negative_prompt="blurry, distorted, low quality, static, bad anatomy",
            width=width,
            height=height,
            num_frames=chunk_num_frames,
            frame_rate=frame_rate,
            num_inference_steps=num_inference_steps,
            guidance_scale=1.0,
            output_type="np",
            return_dict=False,
            max_sequence_length=1024, 
        )
        pipe_kwargs["audio"] = chunk_audio

        video, audio = pipe(**pipe_kwargs)

        chunk_path = os.path.join(TEMP_DIR, f"chunk_{i}.mp4")
        chunk_audio_out = audio[0].float().cpu() if (audio is not None and len(audio) > 0) else None
        audio_sr = 24000  # LTX-2 vocoder default
        encode_video(
            video[0],
            fps=int(frame_rate),
            audio=chunk_audio_out,
            audio_sample_rate=audio_sr,
            output_path=chunk_path,
            video_chunks_number=video_chunks_number,
        )
        chunk_paths.append(chunk_path)

        # Take the LAST frame of this chunk to be the FIRST frame of the next
        last_frame = video[0][-1]
        current_image = Image.fromarray((np.clip(last_frame, 0, 1) * 255).astype(np.uint8))
        del video, audio
        gc.collect()
        clear_memory_cache()

    print("\n🔗 Phase 4: Stitching chunks and syncing audio...")
    video_clips = [VideoFileClip(c) for c in chunk_paths]
    final_video = concatenate_videoclips(video_clips, method="compose")

    # Load original audio and trim to match video length
    source_audio = AudioFileClip(INPUT_AUDIO).subclip(0, total_duration_seconds)
    final_video = final_video.set_audio(source_audio)

    # Write the final file
    final_video.write_videofile(FINAL_OUTPUT, fps=24, codec="libx264", audio_codec="aac")

    # Cleanup
    print("🧹 Phase 5: Cleaning up temporary files...")
    for clip in video_clips:
        clip.close()
    source_audio.close()
    shutil.rmtree(TEMP_DIR)

    print(f"\n✨ SUCCESS! Music video saved as: {FINAL_OUTPUT}")


if __name__ == "__main__":
    if FORCE_CPU:
        print("📍 Mode: CPU (--cpu forced, no GPU/XPU)")
    else:
        xpu_ok = getattr(torch, "xpu", None) and torch.xpu.is_available()
        print(f"📍 XPU available: {xpu_ok}")

    if not os.path.exists(INPUT_IMAGE) or not os.path.exists(INPUT_AUDIO):
        print(f"❌ Error: Ensure {INPUT_IMAGE} and {INPUT_AUDIO} exist!")
    elif not os.path.exists(MODEL_PATH):
        print("❌ Error: LTX-2 model not found!")
        print("   Expected:", MODEL_PATH)
    elif not os.path.isdir(LTX2_COMPONENTS):
        print("❌ Error: LTX-2 components not found!")
        print("   Expected:", LTX2_COMPONENTS)
    else:
        audio_check = AudioFileClip(INPUT_AUDIO)
        duration = int(audio_check.duration)
        audio_check.close()

        print(f"🎵 Audio length detected: {duration} seconds.")

        pipeline = load_pipeline()
        generate_video(pipeline, duration)
