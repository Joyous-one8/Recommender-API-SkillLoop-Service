import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import google.generativeai as genai
import psycopg2
from psycopg2.extras import RealDictCursor
import json
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware

# ... (after app = FastAPI())

app.add_middleware(
    CORSMiddleware,
    # For college projects, ["*"] is the easiest way to allow all frontends
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-2.5-flash')

# Input Schema
class RecommendationRequest(BaseModel):
    user_id: str
    goal: str

# --- Helper: Fetch Skills from Neon ---
def get_user_skills(user_id: str):
    conn = None
    try:
        conn = psycopg2.connect(DATABASE_URL)
        # We use RealDictCursor so we can access columns by name: skill['name']
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Querying the 'skills' table using your specific column names
            query = """
                SELECT name, level 
                FROM skills 
                WHERE user_id = %s
            """
            cur.execute(query, (user_id,))
            skills_list = cur.fetchall()
            return skills_list
    except Exception as e:
        print(f"Database error: {e}")
        return None
    finally:
        if conn:
            conn.close()

# --- The Endpoint ---
@app.post("/api/beta/recommend-skills")
async def recommend_skills(request: RecommendationRequest):
    # 1. Fetch data from your 'skills' table
    existing_skills = get_user_skills(request.user_id)
    
    if existing_skills is None:
        raise HTTPException(status_code=500, detail="Database connection failed")

    # 2. Prepare the skill text for the prompt
    if not existing_skills:
        skills_text = "No prior skills recorded. Start from fundamentals."
    else:
        # Uses your correct DB columns: 'name' and 'level'
        skills_text = "\n".join([f"- {s['name']} (Level: {s['level']})" for s in existing_skills])

    # 3. Your Optimized Prompt
    prompt = f"""
    You are an AI career skill advisor.

    User Goal: {request.goal}

    User already knows the following skills with proficiency:
    {skills_text}

    TASK:
    1. Recommend EXACTLY 3 next skills the user should learn.
    2. Skills must be industry-relevant.
    3. Do NOT repeat existing skills.
    4. Order from most important to least important.

    OUTPUT FORMAT (STRICT JSON ONLY):
    {{
      "recommendations": [
        {{
          "skill": "Skill Name",
          "reason": "Clear explanation of why this follows current skills",
          "difficulty": "Beginner | Intermediate | Advanced"
        }}
      ]
    }}

    Do NOT include any extra text.
    """

    # 4. Gemini Execution
    try:
        response = model.generate_content(
            prompt,
            # This ensures the model output is a valid JSON string
            generation_config={"response_mime_type": "application/json"}
        )
        
        # Parse and return as JSON object
        return json.loads(response.text)

    except Exception as e:
        print(f"AI Error: {e}")
        raise HTTPException(status_code=500, detail="AI generation failed")