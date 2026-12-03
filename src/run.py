"""Runner: build prompts, generate, append to results/<run>/responses.jsonl (resumable)."""
import argparse
import json
import os
import time
from collections import Counter

import yaml

from src.conditions import build_items, length_table, make_g_answer
from src.data import build_samples


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run-name", default="full")
    ap.add_argument("--n", type=int)
    ap.add_argument("--n-trap", type=int)
    ap.add_argument("--lengths", type=int, nargs="+")
    ap.add_argument("--conditions", nargs="+")
    ap.add_argument("--backend", choices=["mlx", "vllm"])
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--q-range", type=int, nargs=2, metavar=("START", "END"),
                    help="keep only main_qs[START:END] (sample is shuffled; use with default --n)")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def load_cfg(a):
    cfg = yaml.safe_load(open(a.config))
    if a.n is not None:
        cfg["n_questions"] = a.n
    if a.n_trap is not None:
        cfg["n_trap"] = a.n_trap
    if a.lengths:
        cfg["lengths"] = a.lengths
    if a.conditions:
        cfg["conditions"] = a.conditions
    if a.backend:
        cfg["backend"] = a.backend
    return cfg


def print_table(items):
    print(f"{'cond':9s}{'level':>6s} {'step':7s}{'n':>6s}{'min':>7s}{'median':>8s}{'max':>7s}")
    for c, l, s, n, lo, med, hi in length_table(items):
        print(f"{c:9s}{l:>6d} {s:7s}{n:>6d}{lo:>7d}{med:>8d}{hi:>7d}")


def read_responses(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def make_batches(pending, batch_size):
    """Order items so C answer + G/G_all recite of one (question, length) are adjacent (shared prefix
    cache); never split such a family across batches. Longest families first."""
    fams = {}
    for it in pending:
        shared = it.condition == "C" or (it.condition in ("G", "G_all") and it.step == "recite")
        fams.setdefault((it.qid, it.level) if shared else (it.key,), []).append(it)
    order = sorted(fams.items(), key=lambda kv: (-max(len(i.prompt_ids) for i in kv[1]), kv[0]))
    batches, cur = [], []
    for _, fam in order:
        cur += sorted(fam, key=lambda i: i.condition)
        if len(cur) >= batch_size:
            batches.append(cur)
            cur = []
    return batches + ([cur] if cur else [])


def mlx_families(pending, qorder):
    """Question-major, level ascending. C answer + G/G_all recite of a (qid, level) form one family."""
    fams = {}
    for it in pending:
        shared = it.condition == "C" or (it.condition in ("G", "G_all") and it.step == "recite")
        fams.setdefault((it.qid, it.level) if shared else (it.key,), []).append(it)
    return sorted(fams.values(), key=lambda f: (qorder[f[0].qid], f[0].level, f[0].key))


def run_items(items, done, backend, tok, qmap, fout, batch_size, model_id, backend_name):
    pending = [i for i in items if i.key not in done]
    print(f"{len(pending)} pending of {len(items)}", flush=True)
    if backend_name == "mlx":  # sequential: one family at a time, saved after each
        batches = mlx_families(pending, {q: n for n, q in enumerate(qmap)})
        gen = backend.generate_family
    else:
        batches = make_batches(pending, batch_size)
        gen = backend.generate
    for bi, batch in enumerate(batches, 1):
        t0 = time.time()
        outs = gen([i.prompt_ids for i in batch], [i.max_new_tokens for i in batch])
        dt = time.time() - t0
        ntok = sum(len(i.prompt_ids) for i in batch)
        print(f"batch {bi}/{len(batches)}: {len(batch)} items, {ntok} prompt tok, {dt:.1f}s, "
              f"{ntok / max(dt, 1e-9):.0f} prompt tok/s", flush=True)
        for it, text in zip(batch, outs):
            q = qmap[it.qid]
            rec = {"key": it.key, "qid": it.qid, "condition": it.condition, "level": it.level,
                   "step": it.step, "qtype": q.qtype, "is_yesno": q.is_yesno,
                   "question": q.question, "gold_answer": q.answer, "prediction": text,
                   "n_prompt_tokens": len(it.prompt_ids), "prompt": tok.decode(it.prompt_ids),
                   "meta": it.meta, "model": model_id, "backend": backend_name,
                   "gen_seconds_batch": dt}
            fout.write(json.dumps(rec) + "\n")
            done[it.key] = rec
        fout.flush()


def main():
    a = parse_args()
    cfg = load_cfg(a)
    all_qs, main_qs, trap_qs, stats = build_samples(cfg["data_path"], cfg["n_questions"],
                                                    cfg["n_trap"], cfg["seed"])
    if a.q_range:
        main_qs = main_qs[a.q_range[0]:a.q_range[1]]
    if not cfg["n_trap"]:
        trap_qs = []
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    items = build_items(tok, cfg, all_qs, main_qs, trap_qs)
    max_len = max(len(i.prompt_ids) + i.max_new_tokens for i in items)
    print(f"{len(items)} items (excluding G-answer); max prompt+gen = {max_len}")
    assert max_len <= cfg["max_model_len"], f"{max_len} > max_model_len {cfg['max_model_len']}"
    print_table(items)
    if a.dry_run:
        print("dry run: nothing written, model not loaded")
        return

    model_id = cfg["model"][cfg["backend"]]
    qids = {"main": [q.qid for q in main_qs], "trap": [q.qid for q in trap_qs]}
    run_dir = os.path.join("results", a.run_name)
    os.makedirs(run_dir, exist_ok=True)
    mpath = os.path.join(run_dir, "manifest.json")
    if os.path.exists(mpath):
        old = json.load(open(mpath))
        if old["qids"] != qids or old["model"] != model_id or old.get("backend") != cfg["backend"]:
            raise SystemExit(f"manifest in {run_dir} has different samples/model/backend; use a new --run-name")
    else:
        manifest = {"config": cfg, "qids": qids, "data_stats": stats, "tokenizer": cfg["tokenizer"],
                    "model": model_id, "backend": cfg["backend"],
                    "item_counts": dict(Counter(i.condition for i in items)),
                    "max_prompt_len": max(len(i.prompt_ids) for i in items)}
        json.dump(manifest, open(mpath, "w"), indent=1)

    rpath = os.path.join(run_dir, "responses.jsonl")
    done = read_responses(rpath)
    qmap = {q.qid: q for q in main_qs + trap_qs}
    from src.model import get_backend
    backend = get_backend(cfg)
    with open(rpath, "a") as fout:
        run_items(items, done, backend, tok, qmap, fout, a.batch_size, model_id, cfg["backend"])
        g_items = []  # phase 2: answer from each recitation
        for it in items:
            if it.condition in ("G", "G_all") and it.step == "recite" and it.key in done:
                g_items.append(make_g_answer(tok, cfg, qmap[it.qid], it.level,
                                             done[it.key]["prediction"], it.key, it.condition))
        if g_items:
            print("phase 2: G answers")
            run_items(g_items, done, backend, tok, qmap, fout, a.batch_size, model_id, cfg["backend"])
    print("done:", rpath)


if __name__ == "__main__":
    main()
