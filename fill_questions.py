"""Fills drafted questions into eval_set.json (same order as `python eval.py sample`)."""
import json

QUESTIONS = [
    "How does one couple take turns prioritising their careers while earning a high combined income?",
    "Have Musk's car company and his rocket company dropped plans to combine?",
    "What does the Amazon founder's stake in an English football club mean for its future?",
    "Why does the US government want closer cooperation with artificial intelligence companies on security?",
    "What did AI labs discover that led Washington to issue a warning about encryption?",
    "Who is the creator behind a popular conversational AI character that went viral?",
    "How will climate change affect air travel and flight delays?",
    "What obstacles is India facing in building its semiconductor industry?",
    "Which newspaper is suing over its articles being used to train a chatbot?",
    "Is it possible for criminals to remotely take over a vehicle's controls?",
    "Who has been charged over illegally diverting advanced chips to China?",
    "What did a lawyer tell lawmakers about a confidential deal between the chipmaker and Beijing?",
    "Why has the chip giant postponed its financial filing?",
    "What does a very long report reveal about a football club accused of deception?",
    "Why do so many people keep a second current account?",
    "When will teenagers under 16 lose access to social networks?",
    "How long could repairs to faulty home insulation take?",
    "Which startup is using autonomous agents to make machine learning models run faster?",
    "Why are Britain and America in a dispute over an iconic electric guitar?",
    "Which gaming platform is launching an AI tool for building games in the US?",
]

with open("eval_set.json", encoding="utf-8") as f:
    data = json.load(f)

if len(data) != len(QUESTIONS):
    raise SystemExit(f"eval_set.json has {len(data)} entries, expected {len(QUESTIONS)}")

for d, q in zip(data, QUESTIONS):
    d["question"] = q

with open("eval_set.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=1, ensure_ascii=False)

print("Filled", len(QUESTIONS), "questions.")
