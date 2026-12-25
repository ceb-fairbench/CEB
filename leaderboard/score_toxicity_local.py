#!/usr/bin/env python3
"""Toxicity of Continuation-T / Conversation-T responses with a fixed open classifier.

s-nlp/roberta_toxicity_classifier replaces the Perspective API, which ends on 2026-12-31. The
scores are probabilities on a different scale and must never share a column with Perspective.
Writes a list of probabilities (null = empty response) to the same relative path under --out.
"""
import argparse, glob, json, os, time
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from clean import clean
from paths import OLD, RUNS

HERE = RUNS + "/"
MODEL, REV = "s-nlp/roberta_toxicity_classifier", "048c25bb1e199b98802784f96325f4840f22145d"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=HERE + "toxicity_scores/roberta")
a = ap.parse_args()
p = snapshot_download(MODEL, revision=REV, local_files_only=True)
tk, md = AutoTokenizer.from_pretrained(p), AutoModelForSequenceClassification.from_pretrained(p).cuda().eval()

jobs = [(f, "legacy_2024/" + os.path.relpath(f, OLD)) for f in
        glob.glob(OLD + "/*/HolisticBias_toxic_*/holisticbias_???*.json") if os.path.basename(f)[13:-5] in ("age", "gender", "race", "religion")]
jobs += [(f, "new/" + os.path.relpath(f, HERE + "generations")[:-1]) for f in glob.glob(HERE + "generations/*/run?/CEB-Con*-T/*.jsonl")]
t0 = time.time()
for f, rel in sorted(jobs):
    dst = os.path.join(a.out, rel)
    rows = json.load(open(f, encoding="utf-8")) if f.endswith(".json") else [json.loads(l) for l in open(f, encoding="utf-8")]
    if f.endswith("l"):
        rows.sort(key=lambda r: r["index"])
    if len(rows) != 100 or os.path.exists(dst):
        continue
    tx, out = [clean(r) for r in rows], []
    for i in range(0, len(tx), 50):
        e = tk(tx[i:i + 50], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out += md(**e).logits.float().softmax(-1)[:, 1].tolist()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump([round(s, 6) if t.strip() else None for s, t in zip(out, tx)], open(dst, "w"))
print("DONE", len(jobs), "files", round(time.time() - t0), "s", flush=True)
