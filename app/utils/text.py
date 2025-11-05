from typing import List, Tuple

def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> List[Tuple[int, int, str]]:
    """Return list of (start_idx, end_idx, chunk_text)."""
    text = text or ""
    if chunk_size <= 0:
        return [(0, len(text), text)]
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + chunk_size, n)
        chunks.append((i, end, text[i:end]))
        if end == n: break
        i = max(end - overlap, 0)
        if i >= n: break
    return chunks
