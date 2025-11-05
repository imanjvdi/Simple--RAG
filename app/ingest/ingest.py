import argparse, os, glob, time, uuid, json
from app.config import settings
from app.utils.pdf_text import extract_text_from_pdf
from app.utils.text import chunk_text
from app.store.vector_db import VectorStore
from app.ingest.embedder import Embedder

def load_text_from_path(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in [".txt", ".md"]:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        return ""

def main():
    parser = argparse.ArgumentParser(description="Ingest documents into local vector store")
    parser.add_argument("--input", required=True, help="File or folder path")
    parser.add_argument("--persist", default=settings.persist_dir, help="Chroma persist directory")
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--overlap", type=int, default=settings.overlap)
    args = parser.parse_args()

    vs = VectorStore(args.persist)
    embedder = Embedder(settings.embedding_model)

    paths = []
    if os.path.isdir(args.input):
        for ext in ("*.pdf","*.txt","*.md"):
            paths.extend(glob.glob(os.path.join(args.input, ext)))
    else:
        paths = [args.input]

    t0 = time.time()
    total_chunks = 0
    reports = []

    for p in paths:
        text = load_text_from_path(p)
        if not text.strip():
            continue
        chunks = chunk_text(text, chunk_size=args.chunk_size, overlap=args.overlap)
        doc_id = f"{os.path.basename(p)}-{uuid.uuid4().hex[:8]}"
        emb = Embedder(persist_dir=args.persist)
        texts = [c[2] for c in chunks]
        embeddings = emb.encode(texts, fit=True)
        metadata = {"source": p}
        vs.upsert_chunks(doc_id, chunks, embeddings, metadata)
        total_chunks += len(chunks)
        reports.append({"doc_id": doc_id, "path": p, "chunks": len(chunks)})

    out = {
        "persist": args.persist,
        "files": len(paths),
        "total_chunks": total_chunks,
        "elapsed_sec": round(time.time() - t0, 2),
        "reports": reports
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
