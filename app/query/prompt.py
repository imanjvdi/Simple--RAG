SYSTEM_PROMPT = """تو یک دستیار دقیق هستی. فقط و فقط از «متن زمینه» که بهت داده می‌شود پاسخ بده.
اگر پاسخ در زمینه نبود، بگو: «اطلاعات کافی در اسناد موجود نیست.»
برای هر ادعا، منبع را به شکل (doc_id:chunk_index) ذکر کن.
مختصر، دقیق و مستند پاسخ بده؛ اطلاعات خارج از زمینه را وارد نکن."""

def build_prompt(question: str, contexts: list[str]) -> str:
    joined = "\n\n---\n\n".join(contexts)
    return f"""{SYSTEM_PROMPT}

Question:
{question}

Context:
{joined}

Answer:
"""
