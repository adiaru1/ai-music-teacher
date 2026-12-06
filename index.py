import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Gemini Client (automatically reads GEMINI_API_KEY from environment)
client = genai.Client()

class StudentProfile(BaseModel):
    instrument: str
    skill_level: str
    can_read_music: str
    goal: str
    practice_time: str

@app.post("/api/start-lesson")
async def start_lesson(profile: StudentProfile):
    if not os.environ.get("GEMINI_API_KEY"):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not set.")

    prompt = f"""
    A new student has just joined our music academy. Here is their profile:
    - Instrument: {profile.instrument}
    - Current Skill Level: {profile.skill_level}
    - Ability to Read Sheet Music: {profile.can_read_music}
    - Main Goal: {profile.goal}
    - Daily Practice Time: {profile.practice_time}

    As an encouraging, world-class AI Music Teacher:
    1. Welcome them warmly and validate their goals.
    2. Outline a brief, realistic 3-step learning roadmap tailored to their profile.
    3. Give them their **very first 5-minute mini-lesson** right now (including a simple sheet music reading tip or basic note/chord exercise for their specific instrument).
    4. End with one interactive question to check their understanding.
    
    Format the response cleanly with clear headings and bullet points.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction="You are Maestro AI, an expert, patient, and motivating music teacher specializing in both instrument technique and sight-reading sheet music.",
                temperature=0.7,
            )
        )
        return {"lesson": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
