"""
Harder retrieval test for the Media Insights Copilot.

    python eval_hard.py

Part 1: 10 questions where several articles compete (hit rate, like eval.py).
Part 2: 5 questions NO article can answer. We compare their top similarity
        score with the scores of correct answers to see if a threshold can
        separate "answerable" from "unanswerable".

Needs eval_set.json (from `python eval.py sample`) and the same index.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
import sys

import media_rag as m

# (keyword found in the expected article's title, question)
OVERLAP = [
    ("Megaspeed", "Which executive faces charges for helping send Nvidia hardware to China?"),
    ("non-public", "What did Nvidia's lawyer tell Congress about a private understanding with China?"),
    ("Nvidia shares fall", "Why did Nvidia's stock slide again after its earnings paperwork was delayed?"),
    ("OpenAI boss", "What did the OpenAI chief say about the US government wanting closer ties over security risks?"),
    ("OpenAI and Anthropic", "What did OpenAI and Anthropic find that led the US to warn about encryption?"),
    ("Inco AI", "Which startup is using AI agents to speed up AI inference?"),
    ("Roblox", "Which platform brought its AI game-making tool to American users?"),
    ("viral AI chatbot", "Who is the person behind the viral AI chatbot?"),
    ("Bezos", "What does the Amazon founder's investment mean for the Merseyside football club?"),
    ("Man City", "What does the 958-page document reveal about Manchester City?"),
]

UNANSWERABLE = [
    "What is the weather forecast for Chennai tomorrow?",
    "Who won the latest cricket World Cup?",
    "How do I bake a sourdough loaf?",
    "What is the current gold price in India?",
    "What are the symptoms of dengue fever?",
]


def ranked(question, k=12):
    hits = m.retrieve(question, k=k)
    links, top = [], hits[0][0]
    for _, c in hits:
        if c["link"] not in links:
            links.append(c["link"])
    return links, top


def main():
    with open("eval_set.json", encoding="utf-8") as f:
        pool = json.load(f)

    print("=== Part 1: overlapping topics ===")
    hits = {1: 0, 3: 0, 5: 0}
    answerable_scores = []
    for key, q in OVERLAP:
        match = next((d for d in pool if key.lower() in d["title"].lower()), None)
        if not match:
            sys.exit(f"No article with '{key}' in eval_set.json")
        links, top = ranked(q)
        rank = links.index(match["expected_link"]) + 1 if match["expected_link"] in links else None
        for k in hits:
            if rank and rank <= k:
                hits[k] += 1
        if rank == 1:
            answerable_scores.append(top)
        if rank != 1:
            print(f"MISS (rank {rank}): {q}\n     expected: {match['title']}")
    n = len(OVERLAP)
    for k, v in hits.items():
        print(f"Hit rate @{k}: {v}/{n} = {v / n:.0%}")

    print("\n=== Part 2: unanswerable questions ===")
    unanswerable_scores = []
    for q in UNANSWERABLE:
        hits_q = m.retrieve(q, k=1)
        score, c = hits_q[0]
        unanswerable_scores.append(score)
        print(f"{score:.2f} | {q}\n     closest: {c['title']}")

    if answerable_scores:
        low = min(answerable_scores)
        high = max(unanswerable_scores)
        print(f"\nLowest score among correct answers: {low:.2f}")
        print(f"Highest score among unanswerable:   {high:.2f}")
        if high < low:
            print(f"A threshold between {high:.2f} and {low:.2f} separates them on this test.")
        else:
            print("The score ranges overlap, so a single threshold would make mistakes.")


if __name__ == "__main__":
    main()
