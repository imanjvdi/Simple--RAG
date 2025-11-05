# app/query/ask.py
from __future__ import annotations

import argparse
import json
import os
from typing import List, Dict, Any

from dotenv import load_dotenv, find_dotenv

# Embedder جدید: TF-IDF (fit در مرحله ingest، transform در مرحله query)
from app.ingest.embedder import Embedder
# وکتور استور مبتنی بر NearestNeighbors (cosine) که قبلاً جایگزین کردیم
from app.store.vector_db import VectorStore
# کلاینت LLM که Gemini/OpenAI را هندل می‌کند
from app.query.llm_client import call_llm
# سازنده‌ی پرامپت (قبلاً داشتی؛ فقط import می‌کنیم)
from app.query.prompt import build_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask a question against the local RAG store.")
    parser.add_argument("--question", required=True, help="سؤال شما")
    parser.add_argument("--persist", default=os.getenv("PERSIST_DIR", "./rag_store"), help="مسیر ذخیره‌سازی ایندکس")
    parser.add_argument("--k", type=int, default=int(os.getenv("K", "5")), help="تعداد نتایج برتر برای بازیابی")
    parser.add_argument("--llm", choices=["none", "gemini", "openai"], default="none", help="ارائه‌دهنده LLM")
    parser.add_argument(
        "--model",
        default=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        help="نام مدل (مثلاً gemini-2.0-flash). اگر --llm=none باشد استفاده نمی‌شود.",
    )
    return parser.parse_args()


def format_citations(ids, distances):
    out = []
    for _id, dist in zip(ids, distances):
        # cosine distance ∈ [0, 2]  →  similarity = 1 - dist  (و بعد کلیپ به [0,1])
        try:
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            out.append(f"({_id}) score={sim:.2f}")
        except Exception:
            out.append(f"({_id})")
    return out



def main():
    # بارگذاری .env
    load_dotenv(find_dotenv(usecwd=True), override=True)

    args = parse_args()

    # 1) آماده‌سازی Embedder (TF-IDF) برای تبدیل کوئری (Transform فقط؛ fit در ingest انجام شده)
    embedder = Embedder(persist_dir=args.persist)
    query_vec = embedder.encode([args.question], fit=False)

    # 2) بارگذاری VectorStore و جست‌وجو
    store = VectorStore(args.persist)
    results: Dict[str, Any] = store.query(query_embeddings=query_vec, k=args.k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    ids = results.get("ids", [[]])[0]
    dists = results.get("distances", [[]])[0]

    # 3) اگر هیچ چیزی برنگشت
    if not docs:
        payload = {
            "question": args.question,
            "answer": "",
            "citations": [],
            "used_k": args.k,
            "note": "هیچ قطعه‌ای یافت نشد. شاید ابتدا ingest را اجرا نکرده‌اید یا فایل متنی استخراج نشده است.",
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    # 4) ساخت پرامپت از کانتکست‌ها
    contexts = docs  # همان متن چانک‌ها
    prompt = build_prompt(args.question, contexts)

    # 5) پاسخ نهایی
    if args.llm in ("gemini", "openai"):
        final_answer = call_llm(args.llm, args.model, prompt) or ""
    else:
        # حالت بدون LLM: برترین چانک‌ها را به‌صورت یکجا برگردان
        final_answer = "\n\n".join(contexts)

    # 6) خروجی استاندارد JSON
    payload = {
        "question": args.question,
        "answer": final_answer,
        "citations": format_citations(ids, dists),
        "metadatas": metas,
        "used_k": args.k,
        "model": args.model if args.llm != "none" else None,
        "llm": args.llm,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
