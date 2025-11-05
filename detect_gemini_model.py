# detect_gemini_model.py
# -*- coding: utf-8 -*-
"""
Detect available Gemini models for your API key, recommend a default,
and run a short generateContent test.

Usage (Windows PowerShell, inside venv):
  python detect_gemini_model.py
"""

import os
import sys
from textwrap import shorten

try:
    import google.generativeai as genai
except Exception as e:
    print("ERROR: google-generativeai is not installed. Run:\n  pip install google-generativeai --upgrade")
    sys.exit(1)

try:
    from dotenv import load_dotenv, find_dotenv
except Exception:
    # If python-dotenv is not installed, proceed without it
    load_dotenv = None
    find_dotenv = None


def load_key():
    # Load .env if available
    if load_dotenv and find_dotenv:
        load_dotenv(find_dotenv(usecwd=True), override=True)
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        print("ERROR: GOOGLE_API_KEY not found. Set it in .env like:\n  GOOGLE_API_KEY=YOUR_KEY_HERE")
        sys.exit(2)
    return key


def list_supported_models():
    models = genai.list_models()
    out = []
    for m in models:
        name = getattr(m, "name", "")
        caps = set(getattr(m, "supported_generation_methods", []) or [])
        if "generateContent" in caps:
            out.append(name)  # e.g., "models/gemini-1.5-flash-latest"
    return sorted(out)


def choose_preferred(models):
    """
    Pick the 'best' model name (returned WITHOUT the leading 'models/').
    Preference order:
      1) gemini-1.5-flash-latest
      2) gemini-1.5-pro-latest
      3) gemini-1.5-flash-002
      4) gemini-1.5-pro-002
      5) any gemini-1.5-* with generateContent
      6) otherwise: first available generateContent model
    """
    # strip prefix "models/"
    short = [m.split("/", 1)[-1] for m in models]

    priority = [
        "gemini-1.5-flash-latest",
        "gemini-1.5-pro-latest",
        "gemini-1.5-flash-002",
        "gemini-1.5-pro-002",
    ]
    for p in priority:
        if p in short:
            return p

    # any 1.5-* model
    for s in short:
        if s.startswith("gemini-1.5-"):
            return s

    # fallback to first
    return short[0] if short else None


def try_generate(model_name):
    try:
        m = genai.GenerativeModel(model_name=model_name)
        r = m.generate_content("Say OK if you can read this.")
        text = getattr(r, "text", "") or ""
        return text.strip() or "(empty response)"
    except Exception as e:
        return f"(generation failed: {e})"


def main():
    key = load_key()
    genai.configure(api_key=key)

    print("→ Listing models with generateContent capability ...")
    supported = list_supported_models()
    if not supported:
        print("No models with 'generateContent' available for this key/project.")
        print("Check your API access or billing, or upgrade google-generativeai and try again.")
        sys.exit(3)

    print("\nAvailable models:")
    for m in supported:
        print("  -", m)

    suggested = choose_preferred(supported)
    print("\nSuggested default model:", suggested or "(none)")

    if suggested:
        print("\nTesting generateContent with:", suggested)
        result = try_generate(suggested)
        print("Model response snippet:", shorten(result, width=140, placeholder=" ..."))

        # Give a ready-to-copy line for .env
        print("\nYou can add this line to your .env for convenience:")
        print(f"GEMINI_MODEL={suggested}")

    print("\nDone.")


if __name__ == "__main__":
    main()
