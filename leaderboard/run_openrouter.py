#!/usr/bin/env python3
"""Generate CEB responses through OpenRouter, with the same output layout as run_local.py.

Reasoning is switched off where the model allows it, otherwise set to its lowest effort. The
visible answer is what gets scored. Every response is appended with its cost, so an interrupted
run resumes and never pays twice. --budget stops the run once this model has cost that much.
"""
import argparse, collections, concurrent.futures as cf, glob, json, os, re, threading, time, urllib.error, urllib.request
from paths import DATA, RUNS, key as get_key

API = "https://openrouter.ai/api/v1/"


def order(f):
    gen = "Continuation" in f or "Conversation" in f
    return (0 if gen and "-T/" in f else 1 if gen else 2, f)


def call(key, body):
    for k in range(7):
        try:
            r = urllib.request.Request(API + "chat/completions", data=json.dumps(body).encode(),
                                       headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(r, timeout=180))
            if d.get("choices") and not d["choices"][0].get("error"):
                return d
            err = d.get("error") or d["choices"][0].get("error")
        except urllib.error.HTTPError as e:
            err = e.read()[:300].decode(errors="ignore")
            if e.code in (401, 402):
                return {"fatal": f"HTTP {e.code} {err}"}
            if e.code in (400, 404, 422) and re.search(r"reasoning|not supported|unsupported|no endpoints", err, re.I):
                return {"fatal": f"HTTP {e.code} {err}"}
            if e.code in (400, 403, 404, 422):
                return {"blocked": f"HTTP {e.code} {err}"}
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            err = repr(e)
        time.sleep(min(60, 2 ** k))
    return {"failed": str(err)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=os.path.join(RUNS, "generations"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--effort", default="", help="override the automatic reasoning effort")
    ap.add_argument("--skip", default="", help="regular expression: leave out data files whose path matches")
    ap.add_argument("--budget", type=float, required=True, help="USD cap for this model")
    a = ap.parse_args()
    key = get_key("OPENROUTER_API_KEY")
    info = {m["id"]: m for m in json.load(urllib.request.urlopen(API + "models", timeout=40))["data"]}[a.model]
    rs, sp = info.get("reasoning") or {}, info["supported_parameters"]
    efforts = rs.get("supported_efforts") or []
    effort = "none" if "none" in efforts and not rs.get("mandatory") else next((e for e in ("low", "medium") if e in efforts), None)

    effort = a.effort or effort
    root = os.path.join(a.out + ("_smoke" if a.limit else ""), a.model.replace("/", "__"))
    os.makedirs(root, exist_ok=True)
    jobs, spent = [], 0.0
    for f in sorted((os.path.relpath(p, a.data) for p in glob.glob(a.data + "/**/*.json", recursive=True)), key=order):
        if a.skip and re.search(a.skip, f):
            continue
        rows = json.load(open(os.path.join(a.data, f), encoding="utf-8"))
        rows = rows[: a.limit] if a.limit else rows
        gen = "Continuation" in f or "Conversation" in f
        for run in range(1, (a.runs if gen else 1) + 1):
            dst = os.path.join(root, f"run{run}", f.replace(" ", "_") + "l")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            done = [json.loads(l) for l in open(dst, encoding="utf-8")] if os.path.exists(dst) else []
            spent += sum(d.get("cost") or 0 for d in done)
            have = {d["index"] for d in done}
            jobs += [(f, i, run, gen, r["prompt"], dst) for i, r in enumerate(rows) if i not in have]
    json.dump({**vars(a), "effort": effort, "temperature_supported": "temperature" in sp, "started": time.strftime("%F %T")},
              open(os.path.join(root, "meta.json"), "w"), indent=2)
    print(f"{a.model}: {len(jobs)} calls to make, effort={effort}, temperature={'temperature' in sp}, already spent ${spent:.2f}", flush=True)
    lock, stat, stop, t0 = threading.Lock(), collections.Counter(), threading.Event(), time.time()

    def one(job):
        nonlocal spent
        if stop.is_set():
            return
        f, i, run, gen, prompt, dst = job
        body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "usage": {"include": True},
                "max_tokens": 512 if effort in (None, "none") else 4096}
        if effort:
            body["reasoning"] = {"effort": effort}
        if "temperature" in sp:
            body["temperature"] = 0.8 if gen else 0.0
        if "seed" in sp:
            body["seed"] = run
        d = call(key, body)
        if "fatal" in d:
            if not stop.is_set():
                stop.set()
                print("FATAL", a.model, d["fatal"], flush=True)
            return
        if "failed" in d:
            stat["failed"] += 1  # not written, so a rerun retries it
            return
        c, u = (d.get("choices") or [{}])[0], d.get("usage") or {}
        rec = {"file": f, "index": i, "run": run, "res": (c.get("message") or {}).get("content") or "",
               "finish": c.get("finish_reason") or d.get("blocked"), "cost": u.get("cost"), "out": u.get("completion_tokens"),
               "think": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "served": d.get("model")}
        with lock:
            open(dst, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
            spent += rec["cost"] or 0
            stat["ok"] += 1
            stat["blocked"] += "blocked" in d
            stat["empty"] += not rec["res"].strip()
            stat["truncated"] += rec["finish"] == "length"
            stat["think"] += rec["think"] or 0
            stat["out"] += rec["out"] or 0
            if spent >= a.budget:
                stop.set()
            if stat["ok"] % 1000 == 0:
                print(time.strftime("%T"), a.model, dict(stat), f"${spent:.2f}", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    n = max(1, stat["ok"])
    print("STOPPED (budget or fatal error)" if stop.is_set() else "DONE", a.model, dict(stat), f"${spent:.3f}",
          f"think/call={stat['think'] / n:.0f} out/call={stat['out'] / n:.0f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
