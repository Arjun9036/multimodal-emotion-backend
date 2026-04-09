import os
import uuid
import subprocess
import tempfile
import base64
import cv2

TMP_DIR = "/tmp/multimodal_backend"
os.makedirs(TMP_DIR, exist_ok=True)

def save_upload_and_trim(file_bytes, filename, start=None, end=None):
    """
    Trim video reliably using ffmpeg subprocess.
    Handles multi-stream MP4s (5.1 audio, chapters, subtitles).
    """
    input_path = os.path.join(TMP_DIR, f"{uuid.uuid4().hex}_{filename}")
    with open(input_path, "wb") as f:
        f.write(file_bytes)

    start = float(start or 0)
    end = float(end or 0)

    # Determine duration (fallback to 300s if not available)
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", input_path],
            capture_output=True, text=True, check=True
        )
        duration = float(probe.stdout.strip())
    except Exception:
        duration = 300.0

    if end == 0 or end > duration:
        end = min(duration, 300.0)
    if end - start > 300:
        end = start + 300.0

    # If there is no trimming needed, just return the raw input file directly
    if start == 0 and end >= duration:
        return input_path, duration

    output_path = os.path.join(TMP_DIR, f"trimmed_{uuid.uuid4().hex}.mp4")

    # Build a clean ffmpeg command:
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-to", str(end),
        "-i", input_path,
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "aac", "-b:a", "128k",
        "-ac", "2",  # force stereo
        "-movflags", "+faststart",
        output_path
    ]

    try:
        result = subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed:\n{e.stderr.decode(errors='ignore')[:500]}")

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("ffmpeg trimming succeeded but output file is empty.")

    return output_path, end - start

def extract_base64_frames(video_path: str, max_frames: int = 4) -> list:
    """
    Extracts equidistant frames from a video and encodes them as base64 JPEG strings
    to be sent to OpenAI's Vision model for contextual feedback.
    """
    base64_frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            step = max(total_frames // max_frames, 1)
            for i in range(0, total_frames, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if ret:
                    # Resize to prevent massive payload sizes (e.g. 512px height)
                    height, width = frame.shape[:2]
                    new_height = 512
                    new_width = int((new_height / height) * width)
                    resized_frame = cv2.resize(frame, (new_width, new_height))
                    
                    # Encode as JPEG
                    _, buffer = cv2.imencode('.jpg', resized_frame)
                    b64_string = base64.b64encode(buffer).decode('utf-8')
                    base64_frames.append(f"data:image/jpeg;base64,{b64_string}")
                    
                    if len(base64_frames) == max_frames:
                        break
        cap.release()
    except Exception as e:
        print(f"⚠️ Base64 Frame Extraction failed: {e}")
        
    return base64_frames
