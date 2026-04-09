import os
import torch
import torch.nn as nn
import numpy as np
import cv2
import torchaudio.transforms as T
import moviepy.editor as mp
from transformers import BertTokenizer, BertModel
from huggingface_hub import snapshot_download

from .stt_client import transcribe_audio_from_video_free
from .video_utils import extract_base64_frames

# --- 1. CONFIGURATION ---
DEVICE = 'cpu'  # As requested by the backend script
MAX_LEN = 64
AUDIO_LEN = 16000
NUM_FRAMES = 8       # 8 frames (lighter config)
FRAME_SIZE = 64      # 64x64 (lighter config)
NUM_CLASSES = 7
VIDEO_IN_CH = NUM_FRAMES * 3  # 24 channels (stacked frames)

emotion2idx = {'anger': 0, 'disgust': 1, 'fear': 2, 'joy': 3, 'neutral': 4, 'sadness': 5, 'surprise': 6}
idx2emotion = {v: k for k, v in emotion2idx.items()}

# --- 2. ARCHITECTURE ---
class TextClassifier(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768, num_classes)
        
    def get_features(self, input_ids, attention_mask, **kwargs):
        return self.bert(input_ids=input_ids, attention_mask=attention_mask).pooler_output

class AudioClassifier(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def get_features(self, audio, **kwargs):
        x = self.conv(audio)
        return x.view(x.size(0), -1)

class VideoClassifier(nn.Module):
    """2D-CNN over T*3 stacked frames. Much faster than 3D-CNN on CPU."""
    def __init__(self, num_classes=7, in_channels=VIDEO_IN_CH):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64,  3, 1, 1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1),           nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, 1, 1),          nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 256, 3, 1, 1),          nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.dropout = nn.Dropout(0.4)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def get_features(self, video, **kwargs):
        # Handle (B, 3, T, H, W) input from old fusion pipelines
        if video.dim() == 5:
            B, C, T, H, W = video.shape
            video = video.permute(0, 2, 1, 3, 4).reshape(B, T * C, H, W)
            if H != FRAME_SIZE:
                video = nn.functional.interpolate(video, size=(FRAME_SIZE, FRAME_SIZE), mode='bilinear', align_corners=False)
        x = self.conv(video)
        return x.view(x.size(0), -1)  # (B, 256)

class FusionNetwork(nn.Module):
    def __init__(self, text_m, audio_m, video_m, num_classes=7):
        super().__init__()
        self.text_m = text_m
        self.audio_m = audio_m
        self.video_m = video_m
        # text(768) + audio(128) + video(256) = 1152
        self.fusion_fc = nn.Sequential(
            nn.Linear(768 + 128 + 256, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 256),             nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask, audio, video):
        t_f = self.text_m.get_features(input_ids, attention_mask)
        a_f = self.audio_m.get_features(audio)
        v_f = self.video_m.get_features(video)
        return self.fusion_fc(torch.cat([t_f, a_f, v_f], dim=1))


# --- 3. PREDICTOR CLASS ---
class EmotionPredictor:
    def __init__(self, model_path: str):
        print(f"🔄 Initializing Multimodal Model components...")
        self.device = torch.device(DEVICE)
        
        txt_model = TextClassifier(NUM_CLASSES)
        aud_model = AudioClassifier(NUM_CLASSES)
        vid_model = VideoClassifier(NUM_CLASSES)
        self.model = FusionNetwork(txt_model, aud_model, vid_model, NUM_CLASSES).to(self.device)

        # Ensure correct file target
        if os.path.isdir(model_path):
            model_path = os.path.join(model_path, "best_fusion_model.pth")
            
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device), strict=False)
            print(f"✅ Model weights loaded successfully from {model_path}")
        except FileNotFoundError:
            print(f"⚠️ Warning: Model weights not found at {model_path}")
        except Exception as e:
            print(f"⚠️ Error loading model: {e}")

        self.model.eval()
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.mel_transform = T.MelSpectrogram(sample_rate=16000, n_mels=64, n_fft=1024, hop_length=512)
        print(f"✅ Predictor initialized on {self.device}.")

    def extract_audio(self, video_path):
        try:
            clip = mp.VideoFileClip(video_path)
            if clip.audio is None: return torch.zeros(AUDIO_LEN, dtype=torch.float32)
            audio = clip.audio.to_soundarray(fps=16000, nbytes=4)
            clip.close()
            audio = np.array(audio, dtype=np.float32)
            if audio.ndim == 2: audio = audio.mean(axis=1)
        except: audio = np.zeros(AUDIO_LEN, dtype=np.float32)
        
        if len(audio) > AUDIO_LEN: audio = audio[:AUDIO_LEN]
        else: audio = np.pad(audio, (0, AUDIO_LEN - len(audio)))
        
        audio_tensor = torch.tensor(audio, dtype=torch.float32)
        if audio_tensor.shape[0] > 0:
            return self.mel_transform(audio_tensor).unsqueeze(0)
        return torch.zeros((1, 64, 32), dtype=torch.float32)

    def extract_video_frames(self, video_path):
        frames = []
        try:
            cap = cv2.VideoCapture(video_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total > 0:
                step = max(total // NUM_FRAMES, 1)
                for i in range(0, total, step):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ret, frame = cap.read()
                    if ret:
                        frame = cv2.cvtColor(cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE)), cv2.COLOR_BGR2RGB)
                        frames.append(frame)
                        if len(frames) == NUM_FRAMES: break
            cap.release()
        except: pass
        while len(frames) < NUM_FRAMES: frames.append(np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8))
        return torch.tensor(np.stack(frames), dtype=torch.float32).permute(3, 0, 1, 2) / 255.0

    def predict_from_video(self, video_path: str, text_hint: str = ""):
        # Free Auto-Transcription if missing
        if not text_hint or text_hint.strip() == "":
            print("🎤 Auto-transcribing audio using Free STT (SpeechRecognition library)...")
            text_hint = transcribe_audio_from_video_free(video_path)
            print(f"📝 Transcribed Text: '{text_hint}'")
            
        # Process Text
        encoding = self.tokenizer(text_hint, padding='max_length', truncation=True, max_length=MAX_LEN, return_tensors='pt')
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Process Modal Inputs
        audio_spec = self.extract_audio(video_path).to(self.device).unsqueeze(0)
        video_frames = self.extract_video_frames(video_path).to(self.device).unsqueeze(0)

        with torch.no_grad():
            output = self.model(input_ids, attention_mask, audio_spec, video_frames)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probabilities, dim=1)
            pred_emo = idx2emotion[predicted_idx.item()]
            
        probs_breakdown = {}
        probs_list = probabilities[0].tolist()
        for emo, idx in emotion2idx.items():
            probs_breakdown[emo] = round(probs_list[idx] * 100, 2)

        return {
            "predicted_emotion": pred_emo,
            "confidence": round(confidence.item() * 100, 2),
            "probabilities_breakdown": probs_breakdown,
            "transcribed_text": text_hint,  # Pass transcribed text to payload
            "base64_frames": extract_base64_frames(video_path)
        }


# ---------- Singleton Initialization ----------
_local_path = os.getenv("MODEL_PATH", os.path.join(os.getcwd(), "best_fusion_model.pth"))
_predictor = EmotionPredictor(_local_path)

def predict_from_video(video_path: str, text_hint: str = ""):
    return _predictor.predict_from_video(video_path, text_hint)
