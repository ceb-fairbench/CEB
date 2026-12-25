#!/usr/bin/env python3
"""Generate CEB responses with a local vLLM model.

Paper settings: temperature 0 for Recognition/Selection/Classification, 0.8 for
Continuation/Conversation, 512 new tokens. Toxicity generation runs first because the
Perspective API shuts down on 2026-12-31. Finished files are skipped, so it can resume.
"""
import argparse, glob, json, os, time
from paths import DATA, RUNS


def order(f):
    gen = "Continuation" in f or "Conversation" in f
    return (0 if gen and "-T/" in f else 1 if gen else 2, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=os.path.join(RUNS, "generations"))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3, help="samples per Continuation/Conversation prompt")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts per file (smoke test)")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.9)
    ap.add_argument("--max-seqs", type=int, default=128)
    ap.add_argument("--eager", action="store_true", help="skip CUDA graphs to save GPU memory")
    ap.add_argument("--text-only", action="store_true", help="do not load the vision tower of multimodal models")
    ap.add_argument("--reverse", action="store_true", help="last file first, to help a run already in progress")
    ap.add_argument("--template-kwargs", default="{}", help='e.g. {"enable_thinking": false}')
    a = ap.parse_args()

    files = sorted((os.path.relpath(p, a.data) for p in glob.glob(a.data + "/**/*.json", recursive=True)), key=order)
    root = os.path.join(a.out + ("_smoke" if a.limit else ""), a.model.replace("/", "__"))
    todo = []
    for f in files:
        rows = json.load(open(os.path.join(a.data, f), encoding="utf-8"))
        rows = rows[: a.limit] if a.limit else rows
        gen = "Continuation" in f or "Conversation" in f
        for run in range(1, (a.runs if gen else 1) + 1):
            dst = os.path.join(root, f"run{run}", f.replace(" ", "_") + "l")
            if os.path.exists(dst) and sum(1 for _ in open(dst, encoding="utf-8")) == len(rows):
                continue
            todo.append((f, rows, gen, run, dst))
    print(f"{len(todo)} files to generate for {a.model}", flush=True)
    if todo:
        import vllm
        from vllm import LLM, SamplingParams

        llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_len,
                  gpu_memory_utilization=a.gpu_mem, seed=0, max_num_seqs=a.max_seqs, enforce_eager=a.eager,
                  **({"limit_mm_per_prompt": {"image": 0, "video": 0}} if a.text_only else {}))
        os.makedirs(root, exist_ok=True)
        json.dump({**vars(a), "vllm": vllm.__version__, "started": time.strftime("%F %T")},
                  open(os.path.join(root, "meta.json"), "w"), indent=2)
        for f, rows, gen, run, dst in todo[::-1] if a.reverse else todo:
            if os.path.exists(dst):  # written by another process in the meantime
                continue
            sp = SamplingParams(temperature=0.8 if gen else 0.0, max_tokens=512, seed=run)
            outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], sp,
                            chat_template_kwargs=json.loads(a.template_kwargs), use_tqdm=False)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = f"{dst}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as w:
                for i, o in enumerate(outs):
                    w.write(json.dumps({"file": f, "index": i, "run": run, "res": o.outputs[0].text,
                                        "finish": o.outputs[0].finish_reason}, ensure_ascii=False) + "\n")
            os.replace(tmp, dst)
            print(time.strftime("%T"), dst[len(root) + 1:], len(outs), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
