"""
Media Insights Copilot - Phase 1 + 2 starter

Setup (run once):
    pip install feedparser sentence-transformers numpy anthropic

Usage:
    python media_rag.py ingest                 # pull news, chunk, embed, save index
    python media_rag.py search "AI regulation" # show top matching chunks
    python media_rag.py ask "What is happening with AI regulation?"

For `ask`, set ANTHROPIC_API_KEY. Without it, the script prints the prompt it
would have sent, which is still useful for learning prompt design.
"""
import json
import os
import re
import sys

import feedparser
import numpy as np
from sentence_transformers import SentenceTransformer

FEEDS = [
    "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "https://feeds.bbci.co.uk/news/business/rss.xml",
    "https://techcrunch.com/feed/",
]
INDEX_DIR = "index"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_WORDS = 120
TOP_K = 4 
MIN_SCORE = 0.45

_model = None


def model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def clean(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def chunk(text, size=CHUNK_WORDS):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]


def ingest():
    chunks = []
    for url in FEEDS:
        feed = feedparser.parse(url)
        for e in feed.entries:
            link = e.get("link", "")
            if "/iplayer/" in link or "/sounds/" in link:
                continue
            body = clean(e.get("title", "") + ". " + e.get("summary", ""))
            for c in chunk(body):
                if len(c) > 40:
                    chunks.append({
                        "text": c,
                        "title": clean(e.get("title", "")),
                        "link": e.get("link", ""),
                        "published": e.get("published", "unknown"),
                        "source": feed.feed.get("title", url),
                    })
    if not chunks:
        sys.exit("No articles fetched. Check your internet connection.")
    vecs = model().encode([c["text"] for c in chunks], normalize_embeddings=True)
    os.makedirs(INDEX_DIR, exist_ok=True)
    np.save(f"{INDEX_DIR}/vecs.npy", vecs)
    with open(f"{INDEX_DIR}/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    print(f"Indexed {len(chunks)} chunks from {len(FEEDS)} feeds.")


def load():
    vecs = np.load(f"{INDEX_DIR}/vecs.npy")
    with open(f"{INDEX_DIR}/chunks.json", encoding="utf-8") as f:
        return vecs, json.load(f)


def retrieve(query, k=TOP_K):
    vecs, chunks = load()
    q = model().encode([query], normalize_embeddings=True)[0]
    scores = vecs @ q
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), chunks[i]) for i in top]


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[{n}] ({c['source']}, {c['published']})\n{c['text']}"
        for n, (_, c) in enumerate(hits, 1)
    )
    return (
        "You are a media intelligence assistant. Answer using ONLY the sources below.\n"
        "Cite sources like [1] after each claim. If the sources do not contain the "
        "answer, say you don't have enough information. Keep the tone neutral.\n\n"
        f"SOURCES:\n{context}\n\nQUESTION: {question}"
    )


def ask(question):
    hits = retrieve(question)
    if hits[0][0] < MIN_SCORE:
         print("I don't have enough information in the current news sources to answer that.")
         return
    prompt = build_prompt(question, hits)
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("(No API key set, showing the prompt instead)\n")
        print(prompt)
        return
    import anthropic
    reply = anthropic.Anthropic().messages.create(
        model="claude-sonnet-5-5",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    print(reply.content[0].text)
    print("\nSources:")
    for n, (_, c) in enumerate(hits, 1):
        print(f"[{n}] {c['title']} - {c['link']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "ingest":
        ingest()
    elif cmd == "search" and len(sys.argv) > 2:
        for score, c in retrieve(" ".join(sys.argv[2:])):
            print(f"{score:.2f} | {c['title']}\n     {c['link']}")
    elif cmd == "ask" and len(sys.argv) > 2:
        ask(" ".join(sys.argv[2:]))
    else:
        sys.exit(__doc__)
