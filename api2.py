# main.py
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import shutil
import os
from enum import Enum
from pydantic import BaseModel
import uuid
from pathlib import Path
import asyncio
import uvicorn

# Import the processing functions from your original script
from app import process_video

app = FastAPI(title="Video Background Processor API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create upload directory if it doesn't exist
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

class BackgroundType(str, Enum):
    COLOR = "Color"
    IMAGE = "Image"
    VIDEO = "Video"

class ProcessingStatus(BaseModel):
    task_id: str
    status: str
    output_path: Optional[str] = None
    error: Optional[str] = None

# Store processing tasks
processing_tasks = {}

async def process_video_task(
    task_id: str,
    input_path: str,
    bg_type: BackgroundType,
    bg_path: Optional[str],
    color: Optional[str]
):
    try:
        processing_tasks[task_id]["status"] = "processing"
        
        # Fixed parameters
        fps = 0
        video_handling = 'slow_down'
        fast_mode = True
        max_workers = 6
        
        # Process the video
        _, output_path, message = process_video(
            input_path,
            bg_type=bg_type.value,
            bg_image=bg_path if bg_type == BackgroundType.IMAGE else None,
            bg_video=bg_path if bg_type == BackgroundType.VIDEO else None,
            color=color if bg_type == BackgroundType.COLOR else None,
            fps=fps,
            video_handling=video_handling,
            fast_mode=fast_mode,
            max_workers=max_workers
        )
        
        # Update task status with all required fields
        processing_tasks[task_id].update({
            "task_id": task_id,
            "status": "completed",
            "output_path": output_path,
            "error": None
        })
        
    except Exception as e:
        # Update task status with all required fields
        processing_tasks[task_id].update({
            "task_id": task_id,
            "status": "failed",
            "output_path": None,
            "error": str(e)
        })

@app.post("/process-video/", response_model=ProcessingStatus)
async def create_video_processing_task(
    video: UploadFile = File(...),
    bg_type: BackgroundType = Form(...),
    background: Optional[UploadFile] = File(None),
    color: Optional[str] = Form(None)
):
    task_id = str(uuid.uuid4())
    
    # Validate input video
    if not video.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Invalid video format")
    
    # Save input video
    input_path = UPLOAD_DIR / f"input_{task_id}.mp4"
    with input_path.open("wb") as buffer:
        shutil.copyfileobj(video.file, buffer)
    
    # Handle background based on type
    bg_path = None
    if bg_type == BackgroundType.COLOR:
        if not color or not color.startswith("#"):
            raise HTTPException(status_code=400, detail="Valid color hex code required")
    elif bg_type in [BackgroundType.IMAGE, BackgroundType.VIDEO]:
        if not background:
            raise HTTPException(status_code=400, detail=f"{bg_type} file required")
        
        extension = '.mp4' if bg_type == BackgroundType.VIDEO else '.png'
        bg_path = str(UPLOAD_DIR / f"bg_{task_id}{extension}")
        with open(bg_path, "wb") as buffer:
            shutil.copyfileobj(background.file, buffer)
    
    # Initialize task with all required fields
    processing_tasks[task_id] = {
        "task_id": task_id,
        "status": "initialized",
        "output_path": None,
        "error": None
    }
    
    # Start processing
    asyncio.create_task(process_video_task(
        task_id,
        str(input_path),
        bg_type,
        bg_path,
        color
    ))
    
    return ProcessingStatus(**processing_tasks[task_id])

@app.get("/status/{task_id}", response_model=ProcessingStatus)
async def get_processing_status(task_id: str):
    if task_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    # Ensure task_id is included in the response
    task_info = processing_tasks[task_id]
    if "task_id" not in task_info:
        task_info["task_id"] = task_id
        
    return ProcessingStatus(**task_info)

@app.get("/download/{task_id}")
async def download_processed_video(task_id: str):
    if task_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task_info = processing_tasks[task_id]
    if task_info["status"] != "completed":
        raise HTTPException(status_code=400, detail="Processing not completed")
    
    output_path = task_info["output_path"]
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Output file not found")
    
    return FileResponse(output_path, filename=f"processed_video_{task_id}.mp4")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)