import os
import uuid
import speech_recognition as sr
import moviepy.editor as mp

def transcribe_audio_from_video_free(video_path: str) -> str:
    """
    Extracts the audio track from a video and transcodes it to WAV to
    send to the free Google Web Speech API for transcription.
    """
    temp_wav_path = f"/tmp/{uuid.uuid4().hex}_audio.wav"
    try:
        # Load video and extract audio
        clip = mp.VideoFileClip(video_path)
        if clip.audio is None:
            return ""
        
        # Write to temporary WAV (required format for SpeechRecognition)
        clip.audio.write_audiofile(temp_wav_path, codec="pcm_s16le", fps=16000, verbose=False, logger=None)
        clip.close()
        
        # Initialize recognizer
        recognizer = sr.Recognizer()
        with sr.AudioFile(temp_wav_path) as source:
            audio_data = recognizer.record(source)
            
        # Call Free Google Web Speech API
        text = recognizer.recognize_google(audio_data)
        
        # Clean up
        if os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
            
        return text.strip()
        
    except sr.UnknownValueError:
        print("⚠️ STT: Google Web Speech API could not understand audio. Falling back to OpenAI Whisper...")
        try:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            with open(temp_wav_path, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1", 
                    file=audio_file
                )
            text = transcript.text.strip()
            print(f"✅ Whisper Fallback Success: {text}")
            return text
        except Exception as e:
            print(f"⚠️ STT Whisper Fallback failed: {e}")
            return ""
    except sr.RequestError as e:
        print(f"⚠️ STT: Could not request results from Google Web Speech API; {e}")
        return ""
    except Exception as e:
        print(f"⚠️ STT failure: {e}")
        return ""
    finally:
        if os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
