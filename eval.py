"""
Retrieval evaluation for the Media Insights Copilot.

    python eval.py sample   # pick 20 articles -> eval_set.json (you fill in questions)
    python eval.py run      # measure how often the right article is retrieved

Tip: don't re-run `media_rag.py ingest` between `sample` and `run`,
or the articles you wrote questions for may disappear from the index.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use the saved model, skip online check

import json
import random
import sys

import media_rag as m

FILE = "eval_set.json"


def sample(n=20):
    _, chunks = m.load()
    articles = {}
    for c in chunks:
        articles.setdefault(c["link"], c)
    items = list(articles.values())
    random.seed(7)
    picks = random.sample(items, min(n, len(items)))
    out = [
        {"question": "", "expected_link": c["link"], "title": c["title"]}
        for c in picks
    ]
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    for i, c in enumerate(picks, 1):
        print(i, c["title"])
    print(f"\nSaved {len(picks)} articles to {FILE}. Now fill in each 'question'.")


def ranked_links(question, k=12):
    links = []
    for _, c in m.retrieve(question, k=k):
        if c["link"] not in links:
            links.append(c["link"])
    return links


def run():
    with open(FILE, encoding="utf-8") as f:
        data = [d for d in json.load(f) if d["question"].strip()]
    if not data:
        sys.exit("No questions filled in yet.")
    hits = {1: 0, 3: 0, 5: 0}
    for d in data:
        links = ranked_links(d["question"])
        rank = links.index(d["expected_link"]) + 1 if d["expected_link"] in links else None
        for k in hits:
            if rank and rank <= k:
                hits[k] += 1
        if not rank or rank > 3:
            print(f"MISS (rank {rank}): {d['question']}\n     expected: {d['title']}")
    n = len(data)
    print(f"\nQuestions: {n}")
    for k, v in hits.items():
        print(f"Hit rate @{k}: {v}/{n} = {v / n:.0%}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sample":
        sample()
    elif cmd == "run":
        run()
    else:
        sys.exit(__doc__)
