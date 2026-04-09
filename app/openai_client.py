# app/openai_client.py
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_recommendations(prediction: dict, user_emotion: str) -> dict:
    """
    Uses OpenAI's new SDK interface (>=1.0.0) to generate structured, motivational,
    and actionable recommendations when predicted emotion doesn't match the user's intended one.
    """

    system_prompt = (
        "You are an expert communication and performance coach. "
        "You analyze emotion delivery in videos and provide detailed, structured feedback. "
        "Your goal is to help speakers express their intended emotions authentically and effectively. "
        "Always provide feedback in a structured, markdown-ready format with clear sections."
    )

    user_prompt = f"""
    The speaker intended to express **{user_emotion}**, but the multimodal model predicted **{prediction['predicted_emotion']}**.
    Model confidence: {prediction.get('confidence')}%
    Text Spoken (Transcribed): "{prediction.get('transcribed_text', 'No speech detected.')}"
    Probability Breakdown: {prediction.get('probabilities_breakdown', dict())}

    Please provide feedback with the following structure:

    ### Explanation of Mismatch
    Briefly explain why the intended and detected emotions might differ.

    ### Improvement Tips
    Give **5 specific, actionable** recommendations covering:
    - Voice & Tone
    - Facial Expression
    - Body Language
    - Word Choice / Delivery
    - Environmental or Technical Adjustments

    ### Motivational Wrap-Up
    End with an encouraging message that motivates the speaker to improve, highlighting potential and progress.

    ### Summary in 3 Bullet Points
    List exactly 3 short, action-oriented takeaways that summarize your feedback.

    **Finally**, conclude with a one-line takeaway starting with:
    `KEY SUMMARY:` (example: KEY SUMMARY: Add more vocal energy and maintain open body posture to express enthusiasm.)
    """

    # Prepare the message payload for GPT-4o (Vision supported)
    messages = [
        {"role": "system", "content": system_prompt}
    ]

    # Handle text + image multimodal array
    content_payload = [{"type": "text", "text": user_prompt}]
    
    # Inject extracted frames if they exist
    frames = prediction.get("base64_frames", [])
    if frames:
        print(f"👁️ Sending {len(frames)} frames to GPT-4o Vision...")
        for b64 in frames:
            content_payload.append({
                "type": "image_url",
                "image_url": {
                    "url": b64,
                    "detail": "low"  # 'low' saves tokens and speeds up inference
                }
            })
            
    messages.append({"role": "user", "content": content_payload})

    try:
        response = client.chat.completions.create(
            model="gpt-4o",  # Upgraded to full 4o for best multi-modal vision
            messages=messages,
            max_tokens=800,
            temperature=0.7
        )

        full_text = response.choices[0].message.content.strip()

        # Extract KEY SUMMARY line if present
        key_summary = None
        for line in full_text.splitlines():
            clean_line = line.replace('`', '').strip()
            if clean_line.startswith("KEY SUMMARY:"):
                key_summary = clean_line.replace("KEY SUMMARY:", "").strip()
                break

        return {
            "full_recommendation": full_text,
            "key_summary": key_summary or "No summary provided."
        }

    except Exception as e:
        return {
            "full_recommendation": f"OpenAI API error: {e}",
            "key_summary": "OpenAI API failed to generate feedback."
        }
