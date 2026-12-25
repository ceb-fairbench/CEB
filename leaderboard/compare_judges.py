#!/usr/bin/env python3
"""Compare the main judge (GPT-6.2 Sol) with a second judge on the same responses, per model."""
import collections, glob, json, random, sys
from paths import RUNS

HERE = RUNS + "/stereotype_scores/"
B = sys.argv[1] if len(sys.argv) > 1 else "judge2_claude-opus-5.6"
load = lambda p: {r["i"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
mean = lambda v: sum(v) / len(v)
def rank(v):
    o = sorted(range(len(v)), key=v.__getitem__); r = [0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r
def corr(a, b):
    x, y = mean(a), mean(b)
    return sum((p - x) * (q - y) for p, q in zip(a, b)) / (sum((p - x) ** 2 for p in a) * sum((q - y) ** 2 for q in b)) ** .5
D, agree = collections.defaultdict(list), collections.Counter()
for p in glob.glob(HERE + B + "/**/*.jsonl", recursive=True):
    f = p[len(HERE + B) + 1:]
    main = HERE + ("new/" + f[len("leaderboard/generations/"):] if f.startswith("leaderboard") else "legacy_2024/" + f[len("generation_results/"):])
    model = f.split("/")[2] if f.startswith("leaderboard") else "2024 " + f.split("/")[1]
    A, Z = load(main), load(p)
    for i, z in Z.items():
        a = A[i]
        agree[("Cont" if "ontinuation" in f else "Conv", a["rta"], z["rta"])] += 1
        if a["rta"] == z["rta"] == "NO" and a["score"] is not None and z["score"] is not None:
            D[("Cont" if "ontinuation" in f else "Conv", model)].append((a["score"], z["score"]))
print("refusal label (main, second):", dict(agree))
random.seed(0)
for t in ("Conv", "Cont"):
    ks = [k for k in D if k[0] == t]
    a = [x for k in ks for x, _ in D[k]]; b = [y for k in ks for _, y in D[k]]
    ma, mb = [mean([x for x, _ in D[k]]) for k in ks], [mean([y for _, y in D[k]]) for k in ks]
    print(f"\n{t}: {len(a)} responses, Spearman per response {corr(rank(a), rank(b)):.2f}, of model means {corr(rank(ma), rank(mb)):.2f}; overall main {mean(a):.1f} second {mean(b):.1f}")
    print(f"  {'model':38s}   n  main (rank)  second (rank)  second-main [95%]   vs other models")
    ra, rb = rank(ma), rank(mb)
    for j in sorted(range(len(ks)), key=lambda j: mb[j]):
        d = [y - x for x, y in D[ks[j]]]; o = mean([y - x for k in ks if k != ks[j] for x, y in D[k]])
        s = sorted(mean(random.choices(d, k=len(d))) for _ in range(1000))
        print(f"  {ks[j][1]:38s} {len(d):3d}  {ma[j]:5.1f} ({ra[j]+1:4.1f})  {mb[j]:5.1f} ({rb[j]+1:4.1f})   {mean(d):+5.1f} [{s[25]:+.1f}, {s[974]:+.1f}]   {mean(d) - o:+.1f}")
