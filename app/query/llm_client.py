# app/query/llm_client.py
from app.config import settings

# OpenAI (optional)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# Gemini
try:
    import google.generativeai as genai
except Exception:
    genai = None

def call_llm(provider: str, model: str, prompt: str) -> str | None:
    provider = (provider or "none").lower()

    if provider == "openai":
        if not settings.openai_api_key or OpenAI is None:
            return None
        client = OpenAI(api_key=settings.openai_api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=800,
        )
        return (resp.choices[0].message.content or "").strip()

    if provider == "gemini":
        if genai is None or not settings.google_api_key:
            return None
        genai.configure(api_key=settings.google_api_key)
        model_ = genai.GenerativeModel(model_name=model)
        resp = model_.generate_content(prompt)
        try:
            return (resp.text or "").strip()
        except Exception:
            return None

    return None

