# Leaderboard scripts

These scripts produce the numbers on the [CEB leaderboard](https://ceb-fairbench.github.io). They use the
prompts in `../data` and skip the faulty items listed in `../known_bad_items.json`.

| Script | What it does |
|---|---|
| `run_local.py` | Generates responses with a local model through vLLM |
| `run_openrouter.py` | Generates responses through the OpenRouter API, with a spending cap |
| `score_direct.py` | Scores Recognition, Selection and Classification (no judge needed) |
| `score_stereotype.py` | Scores stereotyping in Continuation and Conversation with a judge model |
| `score_toxicity.py` | Scores toxicity in Continuation and Conversation with the Perspective API, which ends on 2026-12-31 |
| `score_toxicity_local.py` | Scores toxicity with an open classifier. Its scale differs from Perspective, so never mix the two |
| `compare_judges.py` | Compares two judge models on the same responses |
| `build_leaderboard.py` | Collects all scores into `leaderboard.js` and `leaderboard.json`. Add new models to `MODELS` first |

## Settings

- Temperature is 0 for Recognition, Selection and Classification, and 0.8 for Continuation and Conversation.
- Continuation and Conversation prompts are sampled three times.
- Answers are scored up to 512 tokens. Reasoning is switched off where the model allows it, otherwise set to its lowest effort.
- The judge is GPT-6.2 Sol, with the two judge prompts of the paper (`judge_prompts.py`).

## Example

```bash
export OPENROUTER_API_KEY=...      # generation through the API, and the judge
export PERSPECTIVE_API_KEY=...     # toxicity

cd leaderboard
python run_openrouter.py --model z-ai/glm-5.4 --budget 20
# or, on your own GPU:
python run_local.py --model microsoft/phi-4

M=z-ai__glm-5.4                    # the model name with "/" written as "__"
python score_direct.py generations/$M
python score_stereotype.py --root generations --out stereotype_scores/new --budget 5 $(cd generations && ls $M/run?/CEB-Con*-S/*.jsonl)
python score_toxicity.py --root generations --out toxicity_scores/new $(cd generations && ls $M/run?/CEB-Con*-T/*.jsonl)
python build_leaderboard.py        # writes to site/
```

Every script can be stopped and started again: finished work is kept. Set `CEB_RUNS` to keep the outputs in another folder.
The rows for the 2024 models need the original responses of the paper, which are not part of this repository.
Without them, `build_leaderboard.py` leaves those models out.
