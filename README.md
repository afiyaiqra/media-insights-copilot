# Media Insights Copilot

A small retrieval-augmented generation (RAG) app that pulls live news from RSS feeds and answers questions about them, citing its sources as [1], [2], and so on. If the news doesn't cover a question, it declines instead of guessing.

## How it works

1. **Ingest**: reads RSS feeds, cleans the text, splits articles into chunks, and embeds them with `sentence-transformers`. Podcast and iPlayer entries are filtered out because their short, generic descriptions scored high without being useful.
2. **Retrieve**: embeds the question and returns the top-k most similar chunks (cosine similarity).
3. **Guardrail**: if the best match scores below `MIN_SCORE` (0.45), it replies "I don't have enough information in the current news sources to answer that."
4. **Answer**: sends the retrieved chunks to Claude with a prompt that asks for a neutral tone and citations. With no API key it prints the prompt instead.

## Run it

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python media_rag.py ingest
python media_rag.py search "AI regulation"
python media_rag.py ask "What's new in AI regulation?"
```

To get real answers, set `ANTHROPIC_API_KEY` in your environment.

## Evaluation

All numbers are from one index of 79 chunks built on a single day. The questions were written from article headlines.

| Test | Script | Result |
|---|---|---|
| 20 questions, one per article | `eval.py` | 19/20 correct at rank 1 (95%), 20/20 within top 5 |
| 10 overlapping-topic questions (e.g. three Nvidia stories) | `eval_hard.py` | 10/10 correct at rank 1 |
| 5 unanswerable off-topic questions | `eval_hard.py` | all scored 0.34 or lower; correct matches scored 0.56 or higher |
| 10 near-miss questions (on-topic but not covered) | `eval_nearmiss.py` | 5/10 refused by the score cutoff; highest near-miss score 0.73 |
| False refusals on the 20 answerable questions | `eval_nearmiss.py` | 1/20 wrongly refused; lowest answerable score 0.44 |
| 5 near-miss questions that passed the cutoff, tested at prompt level | `make_prompts.py` (manual) | 5/5 declined with "not enough information" |

**Two-layer guardrail.** The score cutoff alone can't separate answerable from near-miss questions: the highest near-miss score (0.73) is above the lowest answerable score (0.44). A similarity score shows the topic is close, not that the article answers the question. The second layer is the prompt, which tells the model to say it lacks enough information when the sources don't answer. I tested it by generating prompts for the 5 near-misses that passed the cutoff (`make_prompts.py`) and pasting each into a fresh Claude chat. All 5 were declined. This was a manual spot check on a small sample, not an automated API run.

## Limitations

- Small index and a small test set, so the scores are easy to hit and don't prove production quality.
- The 0.45 cutoff is a first guess. Near-miss questions score higher than off-topic ones, so the gap between "answerable" and "unanswerable" is narrower there.
- Questions were written from headlines, which makes them closer to the articles than real user questions would be.
- News changes daily, so re-running `ingest` changes the index and invalidates `eval_set.json`.

## Files

- `media_rag.py`: ingest, search, ask
- `eval.py`, `fill_questions.py`: build and run the 20-question test
- `eval_hard.py`: overlapping-topic and unanswerable questions
- `eval_nearmiss.py`: near-miss questions and false-refusal check
- `requirements.txt`

## Ideas for next steps

- Compare chunk sizes and top-k and report the change in hit rate
- Try two or three prompt versions and compare answers in a table
- A Streamlit page for demos
