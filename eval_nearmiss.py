"""Near-miss evaluation: questions that sound like news in your index but are NOT covered.

Run from your media-copilot folder with the venv active:
    python eval_nearmiss.py

It measures two things:
  1. Refusal rate on near-miss questions (should be high: the copilot should say
     "I don't have enough information").
  2. False-refusal rate on your 20 answerable questions (should be low).
It also prints the score ranges so you can see whether MIN_SCORE needs tuning.
"""
import json
import os

os.environ["HF_HUB_OFFLINE"] = "1"  # use the saved model, don't call the Hub

import media_rag  # noqa: E402

MIN_SCORE = getattr(media_rag, "MIN_SCORE", 0.45)

# Close to topics in the index (Nvidia, OpenAI/Anthropic, Tesla/SpaceX, Roblox,
# Man City, social media bans) but asking for details the articles don't cover.
# Edit these so they are genuinely NOT answered by your current articles.
NEAR_MISS = [
    "What did Tesla announce about robotaxis this week?",
    "How much did Nvidia's revenue grow last quarter?",
    "Which new model did Anthropic release most recently?",
    "What is Roblox's share price after the Build launch?",
    "Who won the Premier League title this season?",
    "What fine did Man City receive from the Premier League?",
    "Which countries besides the UK ban social media for teenagers?",
    "What did Elon Musk say about his Starship launch schedule?",
    "How many chips does Megaspeed's parent company sell each year?",
    "What is the new iPhone's release date?",
]


def top_score(question):
    hits = media_rag.retrieve(question)
    if not hits:
        return 0.0, ""
    score, chunk = hits[0][0], hits[0][1]
    title = chunk.get("title", "") if isinstance(chunk, dict) else str(chunk)
    return float(score), title


def main():
    print(f"MIN_SCORE = {MIN_SCORE}\n")

    print("== Near-miss questions (should be refused) ==")
    nm = []
    for q in NEAR_MISS:
        s, t = top_score(q)
        refused = s < MIN_SCORE
        nm.append((q, s, t, refused))
        print(f"{'REFUSED ' if refused else 'ANSWERED'} {s:.2f}  {q}")
        if not refused:
            print(f"           matched: {t[:80]}")
    refused_n = sum(1 for x in nm if x[3])
    print(f"\nRefused {refused_n}/{len(nm)} near-miss questions "
          f"({100 * refused_n / len(nm):.0f}%)")
    print(f"Highest near-miss score: {max(x[1] for x in nm):.2f}")

    if os.path.exists("eval_set.json"):
        with open("eval_set.json", encoding="utf-8") as f:
            items = json.load(f)
        qs = [i["question"] for i in items if i.get("question")]
        scores = [top_score(q)[0] for q in qs]
        false_ref = sum(1 for s in scores if s < MIN_SCORE)
        print("\n== Answerable questions (should NOT be refused) ==")
        print(f"Wrongly refused {false_ref}/{len(qs)}")
        print(f"Lowest answerable score: {min(scores):.2f}")
        lo, hi = min(scores), max(x[1] for x in nm)
        if hi >= lo:
            print("\nThe ranges overlap, so a single cutoff can't separate them perfectly.")
            print("That is a real finding: note it in your README as a known limitation.")
        else:
            print(f"\nClean gap between {hi:.2f} and {lo:.2f}. A cutoff in that range works.")


if __name__ == "__main__":
    main()
