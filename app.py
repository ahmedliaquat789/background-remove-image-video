import time
import torch
import moviepy.editor as mp
from transformers import AutoModelForImageSegmentation
from torchvision import transforms
from PIL import Image
import numpy as np
import tempfile
from concurrent.futures import ThreadPoolExecutor

torch.set_float32_matmul_precision("medium")
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load both BiRefNet models
birefnet = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)
birefnet.to(device)
birefnet_lite = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_lite", trust_remote_code=True)
birefnet_lite.to(device)

transform_image = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Function to process a single frame
def process_frame(frame, bg_type, bg, fast_mode, bg_frame_index, background_frames, color):
    global device
    try:
        pil_image = Image.fromarray(frame)
        if bg_type == "Color":
            processed_image = process(pil_image, color, fast_mode)
        elif bg_type == "Image":
            processed_image = process(pil_image, bg, fast_mode)
        elif bg_type == "Video":
            background_frame = background_frames[bg_frame_index]  # Access the correct background frame
            bg_frame_index += 1
            background_image = Image.fromarray(background_frame)
            processed_image = process(pil_image, background_image, fast_mode)
        else:
            processed_image = pil_image  # Default to original image if no background is selected
        return np.array(processed_image), bg_frame_index
    except Exception as e:
        print(f"Error processing frame: {e}")
        return frame, bg_frame_index

def process(image, bg, fast_mode=False):
    global device
    try:
        image_size = image.size
        input_images = transform_image(image).unsqueeze(0).to(device)
        model = birefnet_lite if fast_mode else birefnet
        
        with torch.no_grad():
            preds = model(input_images)[-1].sigmoid().cpu()
    except RuntimeError as e:
        if "CUDA" in str(e):
            # Fall back to CPU
            device = "cpu"
            input_images = transform_image(image).unsqueeze(0)
            model = model.to(device)
            with torch.no_grad():
                preds = model(input_images)[-1].sigmoid()
        else:
            raise e
    
    pred = preds[0].squeeze()
    pred_pil = transforms.ToPILImage()(pred)
    mask = pred_pil.resize(image_size)
    
    if isinstance(bg, str) and bg.startswith("#"):
        color_rgb = tuple(int(bg[i:i+2], 16) for i in (1, 3, 5))
        background = Image.new("RGBA", image_size, color_rgb + (255,))
    elif isinstance(bg, Image.Image):
        background = bg.convert("RGBA").resize(image_size)
    else:
        background = Image.open(bg).convert("RGBA").resize(image_size)
    
    image = Image.composite(image, background, mask)
    return image

def process_video(vid, bg_type="Color", bg_image=None, bg_video=None, color="#00FF00", fps=0, video_handling="slow_down", fast_mode=True, max_workers=6):
    try:
        start_time = time.time()
        video = mp.VideoFileClip(vid)
        if fps == 0:
            fps = video.fps
        
        audio = video.audio
        frames = list(video.iter_frames(fps=fps))
        
        processed_frames = []
        print(f"Processing started... Elapsed time: 0 seconds")
        
        if bg_type == "Video":
            background_video = mp.VideoFileClip(bg_video)
            if background_video.duration < video.duration:
                if video_handling == "slow_down":
                    background_video = background_video.fx(mp.vfx.speedx, factor=video.duration / background_video.duration)
                else:  # video_handling == "loop"
                    background_video = mp.concatenate_videoclips([background_video] * int(video.duration / background_video.duration + 1))
            background_frames = list(background_video.iter_frames(fps=fps))
        else:
            background_frames = None
        
        bg_frame_index = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_frame, frames[i], bg_type, bg_image, fast_mode, bg_frame_index + i, background_frames, color) for i in range(len(frames))]

            for i, future in enumerate(futures):
                result, _ = future.result()
                processed_frames.append(result)
                elapsed_time = time.time() - start_time
                print(f"Processing frame {i+1}/{len(frames)}... Elapsed time: {elapsed_time:.2f} seconds")
        
        processed_video = mp.ImageSequenceClip(processed_frames, fps=fps)
        processed_video = processed_video.set_audio(audio)
        
        # Save video in the current directory
        output_filepath = "processed_video.mp4"  # Specify the output filename
        processed_video.write_videofile(output_filepath, codec="libx264")
        
        elapsed_time = time.time() - start_time
        print(f"Processing complete! Elapsed time: {elapsed_time:.2f} seconds")
        return processed_frames[-1], output_filepath, f"Processing complete! Elapsed time: {elapsed_time:.2f} seconds"
    
    except Exception as e:
        print(f"Error: {e}")
        elapsed_time = time.time() - start_time
        return None, f"Error processing video: {e}", f"Error processing video: {e}. Elapsed time: {elapsed_time:.2f} seconds"