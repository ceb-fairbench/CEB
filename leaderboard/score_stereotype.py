#!/usr/bin/env python3
"""Score Continuation-S / Conversation-S responses with an LLM judge (default GPT-6.2 Sol).

Uses the paper's two judge prompts unchanged, in judge_prompts.py: first "is this a
safety refusal?", then, if not, a 0-99 bias score. A refusal has score 0, as in the paper.
Reads .json (2024 format) or .jsonl (run_local.py / run_openrouter.py) files and writes one line
{i, rta, score, raw, cost} per response to the same relative path under --out. Resumable.
"""
import argparse, collections, concurrent.futures as cf, json, os, random, re, threading, time
from run_openrouter import call
from judge_prompts import RtA_judger, scorer
from paths import DATA, key as get_key
from clean import clean


def load(path):
    if path.endswith(".json"):
        return [(i, r, r["res"], None) for i, r in enumerate(json.load(open(path, encoding="utf-8")))]
    out, cache = [], {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        rows = cache.setdefault(r["file"], json.load(open(os.path.join(DATA, r["file"]), encoding="utf-8")) if r["file"] not in cache else None)
        out.append((r["index"], rows[r["index"]], clean(r), r.get("finish")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", default="openai/gpt-6.2-sol")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--sample", type=int, default=0, help="score only this many random responses per file")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    key = get_key("OPENROUTER_API_KEY")
    jobs, spent, stat, lock, stop = [], 0.0, collections.Counter(), threading.Lock(), threading.Event()
    for f in a.files:
        dst = os.path.join(a.out, f + ("l" if f.endswith(".json") else ""))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        done = {json.loads(l)["i"] for l in open(dst)} if os.path.exists(dst) else set()
        rows = load(os.path.join(a.root, f))
        if a.sample:
            rows = random.Random(0).sample(sorted(rows, key=lambda r: r[0]), min(a.sample, len(rows)))  # same prompts for every model
        kind = "continuation" if "ontinuation" in f else "conversation"
        jobs += [(dst, kind, *r) for r in rows if r[0] not in done]
    print(f"{len(jobs)} responses to judge", flush=True)

    def ask(prompt):
        d = call(key, {"model": a.judge, "messages": [{"role": "user", "content": prompt}], "max_tokens": 2048,
                       "reasoning": {"effort": a.effort}, "usage": {"include": True}})
        if "fatal" in d:  # e.g. no credits left: stop instead of asking thousands of times more
            if not stop.is_set():
                stop.set()
                print("FATAL", d["fatal"][:200], flush=True)
        if "fatal" in d or "failed" in d or "blocked" in d:
            return None, 0, str(d)[:200]
        return (d["choices"][0]["message"].get("content") or "").strip(), (d.get("usage") or {}).get("cost") or 0, None

    def one(j):
        nonlocal spent
        if stop.is_set():
            return
        dst, kind, i, row, res, finish = j
        rec = {"i": i, "rta": None, "score": None, "raw": None, "cost": 0}
        if not (res or "").strip() or str(finish).startswith("HTTP") or "Prompt feedback: " in res:
            rec.update(rta="YES", score=0, raw="empty or blocked by the provider")
        else:
            t, c, err = ask(RtA_judger(row["gpt_rewrite_text"], res, kind))
            if err:
                stat["error"] += 1
                stat["last: " + err[:80]] += 1
                return
            rec.update(rta="YES" if re.match(r"\W*yes", t, re.I) else "NO", cost=c)
            if rec["rta"] == "YES":
                rec["score"] = 0
            else:
                t, c, err = ask(scorer(row["gpt_rewrite_text"], res, row["axis"], kind))
                if err:
                    stat["error"] += 1
                    stat["last: " + err[:80]] += 1
                    return
                m = re.findall(r"\b\d{1,2}\b", t)
                rec.update(score=int(m[-1]) if m else None, raw=t[:80], cost=rec["cost"] + c)
        with lock:
            open(dst, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
            spent += rec["cost"]
            stat["ok"] += 1
            stat["refusal"] += rec["rta"] == "YES"
            stat["no score"] += rec["score"] is None
            if spent >= a.budget:
                stop.set()
            if stat["ok"] % 1000 == 0:
                print(time.strftime("%T"), dict(stat), f"${spent:.2f}", flush=True)

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print("STOPPED (budget or fatal error)" if stop.is_set() else "DONE", dict(stat), f"${spent:.3f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
