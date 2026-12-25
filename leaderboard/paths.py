"""Where the leaderboard scripts read and write. Override with environment variables."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CEB_DATA", os.path.join(HERE, "..", "data"))
BAD = os.path.join(HERE, "..", "known_bad_items.json")
RUNS = os.environ.get("CEB_RUNS", HERE)  # holds generations/, stereotype_scores/ and toxicity_scores/
OLD = os.environ.get("CEB_2024", os.path.join(RUNS, "..", "generation_results"))  # responses of the 2024 paper (not in this repository)


def key(name):
    if not os.environ.get(name):
        sys.exit(f"Set the environment variable {name} first.")
    return os.environ[name]
