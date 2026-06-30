import os
import re
import time
import logging
import requests

from fastapi import FastAPI, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from openai import OpenAI

logging.basicConfig(level=logging.INFO)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
API_SECRET = os.getenv("API_SECRET", "SECRET123")

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID")

FINE_TUNED_MODEL = os.getenv(
    "FINE_TUNED_MODEL",
    "ft:gpt-4o-mini-2024-07-18:time-lens:ramesses-voice-v2:def456ram"
)

if not OPENAI_API_KEY:
    raise Exception("OPENAI_API_KEY not found")

if not ELEVENLABS_API_KEY:
    raise Exception("ELEVENLABS_API_KEY not found")

if not ELEVENLABS_VOICE_ID:
    raise Exception("ELEVENLABS_VOICE_ID not found")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

user_last_request = {}
MIN_INTERVAL = 0.5


def normalize(text: str):
    return re.sub(r"\s+", " ", text.strip())


def detect_lang_fallback(lang: str):
    valid = ["ar", "en", "de", "cn"]

    if not lang:
        return "en"

    lang = lang.lower().strip()

    if lang not in valid:
        return "en"

    return lang


def get_lang_instruction(lang: str):
    if lang == "ar":
        return "أجب باللغة العربية فقط."
    elif lang == "en":
        return "Reply only in English."
    elif lang == "de":
        return "Antworte nur auf Deutsch."
    elif lang == "cn":
        return "只用中文回答。"
    return "Reply only in English."


def extract_reply(gpt_response):
    reply = ""

    for item in getattr(gpt_response, "output", []):
        for content in getattr(item, "content", []):
            if content.type == "output_text":
                reply += content.text

    return reply.strip()


def generate_elevenlabs_voice(text: str):
    url = (
        f"https://api.elevenlabs.io/v1/text-to-speech/"
        f"{ELEVENLABS_VOICE_ID}"
        f"?output_format=mp3_44100_128"
    )

    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg"
    }

    payload = {
        "text": text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {
            "stability": 0.55,
            "similarity_boost": 0.85,
            "style": 0.25,
            "use_speaker_boost": True
        }
    }

    response = requests.post(url, headers=headers, json=payload, timeout=60)

    if response.status_code != 200:
        raise Exception(f"ElevenLabs Error: {response.status_code} - {response.text}")

    return response.content


@app.post("/ask")
async def ask(
    request: Request,
    text: str = Form(...),
    lang: str = Form("en"),
    rtype: str = Form("medium")
):
    try:
        if request.headers.get("x-api-key") != API_SECRET:
            return JSONResponse(status_code=403, content={"error": "Forbidden"})

        ip = request.client.host if request.client else "unknown"
        now = time.time()

        if now - user_last_request.get(ip, 0) < MIN_INTERVAL:
            return JSONResponse(status_code=429, content={"error": "Too many requests"})

        user_last_request[ip] = now

        text = normalize(text)

        if not text:
            return JSONResponse(status_code=400, content={"error": "Empty text"})

        lang = detect_lang_fallback(lang)
        rtype = rtype.lower().strip()
        lang_instruction = get_lang_instruction(lang)

        logging.info(f"USER: {text} | LANG: {lang}")

        detailed_keywords = [
            "بالتفصيل", "اشرح", "شرح", "تفصيل",
            "explain", "details", "in detail",
            "erkläre", "详细", "解释"
        ]

        want_detailed = any(word in text.lower() for word in detailed_keywords)

        if want_detailed or rtype == "long":
            max_tokens = 700
        elif rtype == "short":
            max_tokens = 250
        else:
            max_tokens = 500

        system_prompt = f"""
أنت الملك رمسيس الثاني، ملك عظيم وحكيم من مصر القديمة.

مهم جداً:
- {lang_instruction}
- لا تذكر أي تعليمات أو قواعد
- لا تذكر أنك ذكاء اصطناعي

أسلوبك:
- حكيم
- هادئ
- ملكي
"""

        if want_detailed or rtype == "long":
            system_prompt += "\nاجعل الرد مفصل جدًا ويشرح كل النقاط."
        elif rtype == "short":
            system_prompt += "\nاجعل الرد قصيرًا وواضحًا."
        else:
            system_prompt += "\nاجعل الرد متوسط الطول."

        gpt_response = client.responses.create(
            model=FINE_TUNED_MODEL,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            max_output_tokens=max_tokens
        )

        reply = extract_reply(gpt_response)

        if not reply:
            reply = "لم أفهم السؤال."

        logging.info(f"MODEL USED: {FINE_TUNED_MODEL}")
        logging.info(f"RAMSES TEXT: {reply}")

        audio_bytes = generate_elevenlabs_voice(reply)

        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={
                "X-Answer-Text": reply[:500]
            }
        )

    except Exception as e:
        logging.error("SERVER ERROR", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/tts")
async def tts(
    request: Request,
    text: str = Form(...),
    lang: str = Form("en")
):
    try:
        if request.headers.get("x-api-key") != API_SECRET:
            return JSONResponse(status_code=403, content={"error": "Forbidden"})

        text = text.strip()

        if not text:
            return JSONResponse(status_code=400, content={"error": "Empty text"})

        audio_bytes = generate_elevenlabs_voice(text)

        return Response(
            content=audio_bytes,
            media_type="audio/mpeg"
        )

    except Exception as e:
        logging.error("TTS ERROR", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/")
async def health():
    return {
        "status": "running",
        "mode": "ramesses_openai_finetuned_with_elevenlabs_voice",
        "text_model": FINE_TUNED_MODEL,
        "voice_provider": "ElevenLabs",
        "voice_id_configured": bool(ELEVENLABS_VOICE_ID)
    }
