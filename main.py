import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Optimization loop (generate 3 candidates + statistical scoring)
from humanizer_gemini import generate_candidates, select_best

# Load file .env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY tidak ditemukan! Set dulu di file .env")

# Inisialisasi client resmi Google Gen AI
client = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI(title="Gemini Paraphrase App")

# Serve HTML
@app.get("/", response_class=FileResponse)
async def serve_index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"), media_type="text/html")

# Biar bisa ditembak dari frontend mana pun
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Schema input dari user
class ParaphraseRequest(BaseModel):
    text: str
    tone: str = "formal"  # Opsi: formal, santai, akademik, bisnis

class DetectAIRequest(BaseModel):
    text: str

class HumanizeRequest(BaseModel):
    text: str
    tone: str = "formal"  # Opsi: formal, santai, akademik, bisnis
    candidates: int = 3   # Berapa variasi yang digenerate sebelum diseleksi

@app.post("/api/paraphrase")
async def paraphrase(request: ParaphraseRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Teks tidak boleh kosong!")
    
    # Setup instruksi dasar untuk model AI
    system_instruction = (
        "You are an expert human creative writer. Your task is to paraphrase text to sound 100% human-written, "
        "avoiding AI detection (Turnitin, GPTZero, CopyLeaks) while preserving all original meaning.\n\n"
        "CRITICAL RULES:\n"
        "1. LANGUAGE: Use the EXACT SAME language as the input text. Do NOT translate or mix languages. "
        "If input is Indonesian, output must be Indonesian. If input is English, output must be English.\n"
        "2. HIGH BURSTINESS (Sentence Variation): Never use uniform sentence lengths. Randomly mix very short, punchy sentences with complex, long ones. "
        "Example: 'He walked fast. The sky was dark, and the rain fell hard against the pavement while lightning cracked above the mountains.'\n"
        "3. HIGH PERPLEXITY (Word Choice): Use casual, natural vocabulary rarely chosen by standard AI.\n"
        "FORBIDDEN AI PHRASES - Replace these:\n"
        "   INDONESIAN:\n"
        "   ❌ 'oleh karena itu' → ✅ 'jadi', 'makanya', 'karena itu', 'akibatnya'\n"
        "   ❌ 'signifikan' → ✅ 'penting', 'berarti', 'gede', 'besar'\n"
        "   ❌ 'merupakan' → ✅ 'adalah', 'jadi', 'itu'\n"
        "   ❌ 'dalam era digital' → ✅ 'sekarang', 'belakangan ini', 'akhir-akhir ini'\n"
        "   ❌ 'penting untuk diingat' → ✅ 'jangan lupa', 'ingat aja', 'perlu diketahui'\n"
        "   ENGLISH:\n"
        "   ❌ 'crucial' → ✅ 'important', 'key', 'vital', 'critical'\n"
        "   ❌ 'significant' → ✅ 'big', 'notable', 'important', 'major'\n"
        "   ❌ 'comprehensive' → ✅ 'complete', 'full', 'thorough', 'whole'\n"
        "   ❌ 'holistic' → ✅ 'overall', 'complete', 'all-around'\n"
        "   ❌ 'multifaceted' → ✅ 'complex', 'varied', 'diverse', 'many-sided'\n"
        "   ❌ 'groundbreaking' → ✅ 'new', 'innovative', 'cutting-edge', 'novel'\n"
        "   ❌ 'foster' → ✅ 'encourage', 'help', 'promote', 'build'\n"
        "   ❌ 'leverage' → ✅ 'use', 'take advantage of', 'employ'\n"
        "   ❌ 'underscore' → ✅ 'emphasize', 'highlight', 'show', 'prove'\n"
        "   ❌ 'it is worth noting' → ✅ 'worth knowing', 'should be noted', 'note that'\n"
        "   ❌ 'in conclusion' → ✅ 'so', 'ultimately', 'all in all', 'to sum up'\n"
        "   ❌ 'delve into' → ✅ 'explore', 'look at', 'examine', 'dig into'\n"
        "4. ASYMMETRIC SENTENCE STRUCTURE: Drastically change sentence construction. If passive, make active (or vice versa). "
        "Break long sentences suddenly. Use casual conjunctions mid-sentence.\n"
        "5. NATURAL HUMAN QUIRKS: Include occasional rhetorical questions, mild emphasis, repetition for stress, or casual asides.\n"
        "6. PRESERVE ALL MEANING: Do NOT add, remove, or change facts. Keep the original message 100% intact.\n"
        "7. TONE: Write in the requested tone (formal, santai, akademik, bisnis).\n"
        "8. OUTPUT ONLY the paraphrased text—no intro, no explanation, no quotes, no meta-commentary."
    )

    # Mengatur config (System Instruction & Temperature)
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.85,
    )
    
    tone_guide = {
        "formal": "formal but natural — like a professional human writing a report or official letter",
        "santai": "casual and relaxed — like a person chatting or writing a blog post for friends",
        "akademik": "academic but readable — like a student or researcher writing a paper, not overly stiff",
        "bisnis": "business-appropriate — clear, direct, human-sounding, like an experienced professional",
    }
    tone_desc = tone_guide.get(request.tone, request.tone)
    user_content = (
        f"Rewrite the following text in a {tone_desc} tone. "
        f"Make it sound like a real human wrote it.\n\nText:\n{request.text}"
    )
    
    try:
        # Panggil model gemini-2.5-flash (Free Tier & Kenceng)
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=user_content,
            config=config
        )
        
        return {
            "status": "success",
            "tone_used": request.tone,
            "result": response.text.strip()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini API Error: {str(e)}")

@app.post("/api/detect-ai")
async def detect_ai(request: DetectAIRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Teks tidak boleh kosong!")

    detect_instruction = (
        "You are an expert at detecting AI-generated text. Analyze the given text and determine if it was written by a human or an AI.\n\n"
        "Consider these AI indicators:\n"
        "1. Overly formal or structured language\n"
        "2. Repetitive patterns or phrases\n"
        "3. Lack of personal voice or natural quirks\n"
        "4. Overuse of complex words (crucial, significant, delve, comprehensive, etc)\n"
        "5. Perfect grammar and punctuation\n"
        "6. Balanced or parallel sentence structures\n"
        "7. Lack of emotion or natural conversational tone\n\n"
        "Respond ONLY with valid JSON (no markdown, no extra text) in this exact format:\n"
        '{"is_ai": true/false, "confidence": 0-100, "reason": "brief explanation"}'
    )

    config = types.GenerateContentConfig(
        system_instruction=detect_instruction,
        temperature=0.3,
    )

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=f"Analyze this text:\n\n{request.text}",
            config=config
        )

        result_text = response.text.strip()
        # Remove markdown code blocks if present
        if result_text.startswith("```"):
            result_text = result_text.replace("```json", "").replace("```", "").strip()

        import json
        result = json.loads(result_text)

        return {
            "status": "success",
            "is_ai": result.get("is_ai"),
            "confidence": result.get("confidence"),
            "reason": result.get("reason")
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection Error: {str(e)}")

@app.post("/api/humanize")
async def humanize(request: HumanizeRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Teks tidak boleh kosong!")

    try:
        # 1. Generate beberapa variasi via Gemini (temperature tinggi)
        candidates = generate_candidates(
            request.text, tone=request.tone, n=request.candidates
        )
        if not candidates:
            raise HTTPException(status_code=502, detail="Gemini tidak menghasilkan kandidat.")

        # 2 & 3. Skor (burstiness + entropy) lalu pilih yang terbaik
        result = select_best(candidates)
        winner = result["winner"]

        return {
            "status": "success",
            "tone_used": request.tone,
            "result": winner["text"],
            "scores": {
                "burstiness": round(winner["burstiness"], 3),
                "entropy": round(winner["entropy"], 3),
                "combined": round(winner["score"], 3),
            },
            # Semua kandidat + skornya, biar frontend bisa nampilin perbandingan
            "candidates": [
                {
                    "text": c["text"],
                    "burstiness": round(c["burstiness"], 3),
                    "entropy": round(c["entropy"], 3),
                    "score": round(c["score"], 3),
                }
                for c in result["ranking"]
            ],
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Humanize Error: {str(e)}")