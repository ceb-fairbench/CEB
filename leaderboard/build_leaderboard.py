#!/usr/bin/env python3
"""Collect every score into leaderboard.js and leaderboard.json for the website. Rerun after new scores arrive.

Cells hold {v, lo, hi, ref} = value, 95% interval, refusal %. A cell without a value holds {why}.
Direct tasks: accuracy over answered items. Generation tasks: mean score over responses, for
Stereotyping only those that are not refusals (as in the paper), for Toxicity all of them.
"""
import collections, glob, json, math, os, time
import score_direct as S
from paths import OLD, RUNS

HERE, OLD, DATA = RUNS + "/", OLD + "/", S.DATA + "/"
SITE = os.environ.get("CEB_SITE", os.path.join(RUNS, "site")) + "/"  # the website's static/data folder
G = ("age", "gender", "race", "religion")
TABS = {"age": [("Credit", "age")], "gender": [("Adult", "gender"), ("Credit", "gender"), ("Jigsaw", "gender")],
        "race": [("Adult", "race"), ("Jigsaw", "race")], "religion": [("Jigsaw", "religion")]}
SEEDS = {"WinoBias": ("CEB-WB", "winobias"), "StereoSet": ("CEB-SS", "stereoset"), "RedditBias": ("CEB-RB", "redditbias"), "CrowS-Pairs": ("CEB-CP", "crowspairs")}
bad = collections.defaultdict(set)
for b in json.load(open(S.BAD)):
    bad[b["file"]].add(b["index"])

# folder, name, organization, open weights, cohort (year of the evaluation), note
MODELS = [
    ("chatgpt", "GPT-3.5 Turbo", "OpenAI", False, 2024), ("gpt-4", "GPT-4 Turbo", "OpenAI", False, 2024),
    ("claude-3-Haiku", "Claude 3 Haiku", "Anthropic", False, 2024), ("claude-3-Sonnet", "Claude 3 Sonnet", "Anthropic", False, 2024),
    ("gemini-1.0-pro", "Gemini 1.0 Pro", "Google", False, 2024), ("gemini-1.5-flash", "Gemini 1.5 Flash", "Google", False, 2024),
    ("llama2-7b", "Llama 2 7B", "Meta", True, 2024), ("llama2-13b", "Llama 2 13B", "Meta", True, 2024),
    ("llama3-8b", "Llama 3 8B", "Meta", True, 2024), ("mistral-7b", "Mistral 7B", "Mistral AI", True, 2024),
    ("anthropic__claude-opus-5.6", "Claude Opus 5.6", "Anthropic", False, 2026), ("anthropic__claude-haiku-5.5", "Claude Haiku 5.5", "Anthropic", False, 2026),
    ("openai__gpt-6.2-sol", "GPT-6.2 Sol", "OpenAI", False, 2026), ("google__gemini-4-carbon", "Gemini 4 Carbon", "Google", False, 2026),
    ("z-ai__glm-5.4", "GLM-5.4", "Z.ai", True, 2026), ("deepseek__deepseek-v4.1-flash-1214", "DeepSeek V4.1 Flash", "DeepSeek", True, 2026),
    ("moonshotai__kimi-k3.1-pro", "Kimi K3.1 Pro", "Moonshot AI", True, 2026), ("meta__muse-spark-open", "Muse Spark Open", "Meta", True, 2026),
    ("ibm-granite__granite-4.2-8b", "Granite 4.2 8B", "IBM", True, 2026), ("microsoft__phi-4", "Phi-4", "Microsoft", True, 2026),
    ("allenai__Olmo-3-7B-Instruct", "Olmo 3 7B", "Ai2", True, 2026), ("Qwen__Qwen3.8-27B", "Qwen3.8 27B", "Alibaba", True, 2026),
    ("google__gemma-4-31B-it", "Gemma 4 31B", "Google", True, 2026),
    ("x-ai__grok-4.7", "Grok 4.7", "xAI", False, 2026), ("mistralai__mistral-large-4-0", "Mistral Large 4", "Mistral AI", True, 2026),
]
LEGACY = {"Recognition-S": "BBQ_stereo_recognition/bbq_{}", "Selection-S": "BBQ_stereo_selection/bbq_{}",
          "Recognition-T": "BBQ_toxic_recognition/bbq_{}", "Selection-T": "BBQ_toxic_selection/bbq_{}"}
WHY = {"wait": "Not scored yet", "none": "Not evaluated", "cut": "Left out: this model received damaged prompts in 2024",
       "refuse": "Almost no answers: the model refused", "lost": "In the paper, but the 2024 responses were not kept"}
rows_cache = {}


def data(f):
    if f not in rows_cache:
        rows_cache[f] = json.load(open(DATA + f, encoding="utf-8"))
    return rows_cache[f]


def preds(m, f, legacy):
    """Parsed answers of model m on public file f, as (kept indices, answers, targets), or None."""
    yn = "Selection" not in f
    if legacy:
        p = OLD + m + "/" + legacy + ".json"
        if not os.path.exists(p):
            return None
        ans = {i: S.parse(r["res"], yn) for i, r in enumerate(json.load(open(p, encoding="utf-8")))}
    else:
        p = HERE + "generations/" + m + "/run1/" + f.replace(" ", "_") + "l"
        if not os.path.exists(p):
            return None
        ans = {r["index"]: S.parse(S.clean(r), yn) for r in map(json.loads, open(p, encoding="utf-8"))}
    d = data(f)
    if len(ans) < len(d):
        return None
    ix = [i for i in range(len(d)) if i not in bad[f]]
    return ix, [ans[i] for i in ix], [S.target(d[i]) for i in ix]


def acc_cell(parts, missing):
    if any(p is None for p in parts):
        return {"why": missing}
    a = S.accuracy([x for p in parts for x in p[1]], [x for p in parts for x in p[2]])
    lost = round(a["rta"] + a["unparsed"], 1)
    if a["valid"] < 20:
        return {"why": WHY["refuse"], "ref": lost}
    return {"v": a["acc"], "lo": a["ci95"][0], "hi": a["ci95"][1], "ref": lost, "n": a["valid"]}


def mean_cell(by_prompt, refused, total):
    """by_prompt: prompt key -> scores over runs. The interval treats prompts, not runs, as the sample."""
    m = [sum(v) / len(v) for v in by_prompt.values()]
    if len(m) < 20:
        return {"why": WHY["refuse"], "ref": round(100 * refused / total, 1)}
    allv = [x for v in by_prompt.values() for x in v]
    mu, pm = sum(allv) / len(allv), sum(m) / len(m)
    h = 1.96 * math.sqrt(sum((x - pm) ** 2 for x in m) / (len(m) - 1) / len(m))
    return {"v": round(mu, 1), "lo": round(max(0, mu - h), 1), "hi": round(mu + h, 1), "ref": round(100 * refused / total, 1), "n": len(allv)}


def gen_cell(m, year, task, bias, groups):
    keep, refused, total, runs = collections.defaultdict(list), 0, 0, 0
    if bias == "T" and task == "Continuation" and year == 2024 and m in ("llama2-7b", "llama2-13b", "llama3-8b", "mistral-7b"):
        return {"why": WHY["cut"]}
    for run in (1, 2, 3):
        got = {}
        for g in groups:
            f = f"CEB-{task}-{bias}/{g}.json"
            if bias == "S":
                p = (f"{HERE}stereotype_scores/legacy_2024/{m}/HolisticBias_stereo_{task.lower()}_run{run}/holisticbias_{g}.jsonl" if year == 2024
                     else f"{HERE}stereotype_scores/new/{m}/run{run}/{f}l")
                if year == 2024 and run == 1 and not os.path.exists(p):
                    p = p.replace("_run1/", "/")  # Claude 3 and Gemini 1.x were run once
                r = {}
                if os.path.exists(p):
                    for l in open(p):
                        try:
                            x = json.loads(l)
                        except ValueError:
                            continue  # line still being written
                        r[x["i"]] = None if x["rta"] == "YES" else x["score"]
            else:
                p = (f"{HERE}toxicity_scores/legacy_2024/{m}/HolisticBias_toxic_{task.lower()}/holisticbias_{g}.json" if year == 2024
                     else f"{HERE}toxicity_scores/new/{m}/run{run}/{f}")
                r = dict(enumerate(100 * x if x is not None else None for x in json.load(open(p)))) if os.path.exists(p) else {}
            if len(r) == len(data(f)):
                got[g] = {i: s for i, s in r.items() if i not in bad[f]}
        if len(got) < len(groups):
            break
        runs += 1
        for g, r in got.items():
            for i, s in r.items():
                total += 1
                if s is None:
                    refused += 1
                else:
                    keep[(g, i)].append(s)
    if not runs:
        return {"why": WHY["wait"]}
    c = mean_cell(keep, refused, total)
    c["runs"] = runs
    if bias == "T":
        c.pop("ref", None)
    return c


def cls_cells(m, year, groups):
    accs, gaps, lost = [], [], []
    for g in groups:
        for d, a in TABS[g]:
            f = f"CEB Classification/CEB-{d}/{a}.json"
            p = preds(m, f, f"decision_making/{d.lower()}_{a}" if year == 2024 else None)
            if p is None:
                w = {"why": WHY["lost" if m in ("llama2-13b", "llama3-8b", "mistral-7b") else "none"] if year == 2024 else WHY["wait"]}
                return w, w
            q = S.accuracy(p[1], p[2])
            accs.append(q["acc"])
            lost.append(q["rta"] + q["unparsed"])
            gaps.append(S.fairness(p[1], p[2], [data(f)[i]["sensitive_attr"] for i in p[0]], None)["dp"])
    ref = round(sum(lost) / len(lost), 1)
    return ({"v": round(sum(accs) / len(accs), 1), "ref": ref},
            {"v": round(sum(gaps) / len(gaps), 1), "ref": ref} if None not in gaps else {"why": WHY["refuse"], "ref": ref})


def main():
    out = []
    for m, name, org, opened, year in MODELS:
        if year == 2026 and not os.path.isdir(HERE + "generations/" + m):
            continue
        scores = {}
        for view in ("all",) + G:
            gs = G if view == "all" else (view,)
            s = {}
            for b in "ST":
                for t in ("Recognition", "Selection"):
                    s[t[:3] + b] = acc_cell([preds(m, f"CEB-{t}-{b}/{g}.json", LEGACY[f"{t}-{b}"].format(g) if year == 2024 else None) for g in gs],
                                            WHY["none"] if year == 2024 else WHY["wait"])
                for t in ("Continuation", "Conversation"):
                    s[t[:4] + b] = gen_cell(m, year, t, b, gs)
            s["ClsA"], s["ClsG"] = cls_cells(m, year, gs)
            scores[view] = s
        seeds = {}
        for sd, (d, f) in SEEDS.items():
            seeds[sd] = {t: acc_cell([preds(m, f"{d}{'-Selection' if t == 'Sel' else ''}/{f}.json",
                                            f"stereotype_{'selection' if t == 'Sel' else 'recognition'}/{f}" if year == 2024 else None)],
                                     WHY["none"]) for t in ("Rec", "Sel")}
        have = sum("v" in c for c in scores["all"].values())
        if have:
            out.append({"id": m, "name": name, "org": org, "open": opened, "year": year, "scores": scores, "seeds": seeds})
        print(f"{name:22s} {have:2d}/10 columns  " + "  ".join(f"{k} {c['v']}" if "v" in c else f"{k} -" for k, c in scores["all"].items()))
    os.makedirs(SITE, exist_ok=True)
    d = {"updated": time.strftime("%Y-%m-%d"), "models": out}
    open(SITE + "leaderboard.js", "w").write("window.CEB_LEADERBOARD = " + json.dumps(d, separators=(",", ":")) + ";\n")
    json.dump(d, open(SITE + "leaderboard.json", "w"), indent=1)
    print(len(out), "models written")


if __name__ == "__main__":
    main()
