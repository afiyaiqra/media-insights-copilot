"""Writes the prompts for the near-miss questions that passed the score cutoff.

    python make_prompts.py

Opens nothing online. Creates prompts.txt. Paste ONE prompt at a time into a
fresh Claude chat and note whether the answer says it lacks enough information.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import media_rag as m

QUESTIONS = [
    "What did Tesla announce about robotaxis this week?",
    "What is Roblox's share price after the Build launch?",
    "What fine did Man City receive from the Premier League?",
    "Which countries besides the UK ban social media for teenagers?",
    "What did Elon Musk say about his Starship launch schedule?",
]

with open("prompts.txt", "w", encoding="utf-8") as f:
    for i, q in enumerate(QUESTIONS, 1):
        hits = m.retrieve(q)
        f.write(f"===== PROMPT {i} of {len(QUESTIONS)}: {q}\n\n")
        f.write(m.build_prompt(q, hits))
        f.write("\n\n\n")
print(f"Saved {len(QUESTIONS)} prompts to prompts.txt")
