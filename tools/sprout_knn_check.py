#!/usr/bin/env python3
"""k-nearest-neighbours router check on SPROUT (request 212). No paid calls.

SPROUT (CARROT-LLM-Routing/SPROUT on Hugging Face) holds text questions, each
answered by 13 language models, with every answer scored and its tokens
counted. This script embeds every question with a small local text-embedding
model, sentence-transformers/all-MiniLM-L6-v2, and runs a k-nearest-neighbours
router on the laptop processor.

The router, for one question:
  1. find the k training questions whose embeddings have the highest cosine
     similarity to it (ties in similarity go to the lower training row);
  2. for each of the 13 models, average its scores on those k neighbours;
  3. pick the model with the highest average; among ties (within 1e-9),
     the one with fewer mean tokens (input plus output) on the neighbours;
     among remaining ties, the first model in the file's column order.

k is chosen from 5, 10, 20, 50 and 100 on the validation split only (highest
validation mean score; ties go to the smaller k). The test split is then used
once, to score the router and the four choosers of the rule check
(sprout_rule_check.py): best possible, best single model (GPT-4o), the
best-model-per-source rule and random model.

Embeddings are cached in the embeddings folder, outside every repository, and
reused on a rerun when the model revision, the input limit and the question
keys all match.

Run (data and model folders outside every repository, script outside both):
  UV_CONSTRAINT=<file holding torch<2.15> HF_HUB_OFFLINE=1 \
  uvx --offline --python 3.13 --with torch --with transformers --with numpy \
      --with pyarrow --with pandas python -I \
      tools/sprout_knn_check.py ~/data/sprout \
      ~/data/models/all-MiniLM-L6-v2 \
      ~/data/sprout_embeddings \
      --rule-results records/sprout_rule_check_12-14-2026-rev01_results.json \
      --out records/sprout_knn_check_12-14-2026-rev01_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

# Python's -I flag leaves the script's own folder off the import path. Add back
# this tools folder only, to reuse the rule check's loading code.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from sprout_rule_check import N_BOOT, SEED, SPLITS, load_split, model_names, pick_best  # noqa: E402

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_TOKENS = 256  # the makers' input limit (sentence_bert_config.json), special tokens included
BATCH = 64
KS = (5, 10, 20, 50, 100)
TOL = 1e-9
SAME_ORDER_CHECK = 256  # test questions re-embedded one at a time, as a padding check


def load_prompts(data_dir: Path, split: str) -> tuple[np.ndarray, list[str]]:
    """Read the key and the question text of one split, in file order."""
    files = sorted((data_dir / "data").glob(f"{split}-*.parquet"))
    keys: list[str] = []
    texts: list[str] = []
    for f in files:
        t = pq.ParquetFile(f).read(columns=["key", "prompt"])
        keys += t.column("key").to_pylist()
        texts += t.column("prompt").to_pylist()
    return np.array(keys), texts


class Embedder:
    """Mean pooling over the last layer, then unit length, as the model's
    modules.json prescribes. Loads safetensors weights only, no remote code."""

    def __init__(self, model_dir: Path) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.manual_seed(SEED)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, trust_remote_code=False
        ).eval()

    def lengths(self, texts: list[str]) -> np.ndarray:
        """Word pieces per text before truncation, the two special tokens included."""
        ids = self.tok(texts, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
        return np.array([len(x) for x in ids])

    def encode(self, texts: list[str], order: np.ndarray | None = None, batch: int = BATCH) -> np.ndarray:
        torch = self.torch
        n = len(texts)
        order = np.arange(n) if order is None else order
        out = np.zeros((n, self.model.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                enc = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                               max_length=MAX_TOKENS, return_tensors="pt")
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out[idx] = torch.nn.functional.normalize(pooled, p=2, dim=1).numpy()
        return out


def keys_digest(keys: np.ndarray) -> str:
    return hashlib.sha256("\n".join(map(str, keys)).encode()).hexdigest()


def get_embeddings(split: str, keys: np.ndarray, texts: list[str], emb_dir: Path,
                   embedder_box: dict, model_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load cached embeddings if they match; otherwise compute and save them."""
    stem = emb_dir / f"minilm_l6_v2_{split}"
    meta_path = stem.with_suffix(".json")
    want = {"model": MODEL_ID, "revision": MODEL_REVISION, "max_tokens": MAX_TOKENS,
            "rows": len(keys), "keys_sha256": keys_digest(keys)}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if all(meta.get(k) == v for k, v in want.items()):
            emb = np.load(f"{stem}_emb.npy", allow_pickle=False)
            lens = np.load(f"{stem}_lengths.npy", allow_pickle=False)
            print(f"{split}: reused cached embeddings {emb.shape}")
            return emb, lens, meta
    if "e" not in embedder_box:
        embedder_box["e"] = Embedder(model_dir)
    e = embedder_box["e"]
    t0 = time.time()
    lens = e.lengths(texts)
    order = np.argsort(lens, kind="stable")  # similar lengths share a batch, so less padding
    emb = e.encode(texts, order)
    secs = time.time() - t0
    np.save(f"{stem}_emb.npy", emb, allow_pickle=False)
    np.save(f"{stem}_lengths.npy", lens, allow_pickle=False)
    meta = dict(want, embed_seconds=round(secs, 1),
                emb_sha256=hashlib.sha256(Path(f"{stem}_emb.npy").read_bytes()).hexdigest())
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{split}: embedded {len(texts)} questions in {secs:.0f} s")
    return emb, lens, meta


def top_neighbours(q: np.ndarray, tr: np.ndarray, kmax: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """For each query row, the kmax training rows with the highest cosine
    similarity (the vectors have unit length, so cosine is the dot product).
    Ties in similarity go to the lower training row, so the result does not
    depend on the partition algorithm."""
    n = len(q)
    nbrs = np.empty((n, kmax), dtype=np.int64)
    sims_out = np.empty((n, kmax), dtype=np.float32)
    for s in range(0, n, chunk):
        sims = q[s:s + chunk] @ tr.T
        part = np.argpartition(-sims, kmax - 1, axis=1)[:, :kmax]
        thr = np.take_along_axis(sims, part, axis=1).min(axis=1)
        for r in range(sims.shape[0]):
            cand = np.flatnonzero(sims[r] >= thr[r])
            o = np.lexsort((cand, -sims[r, cand]))[:kmax]
            nbrs[s + r] = cand[o]
            sims_out[s + r] = sims[r, cand[o]]
    return nbrs, sims_out


def route(nbrs: np.ndarray, k: int, tr_score: np.ndarray, tr_tok: np.ndarray) -> np.ndarray:
    """The router's model index for each query row, using its first k neighbours."""
    nb = nbrs[:, :k]
    avg = tr_score[nb].mean(axis=1)
    tok = tr_tok[nb].mean(axis=1)
    tied = avg >= avg.max(axis=1, keepdims=True) - TOL
    return np.argmin(np.where(tied, tok, np.inf), axis=1)  # argmin keeps the first among equal tokens


def ci(x: list[float]) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data_dir", type=Path, help="SPROUT folder holding data/*.parquet")
    ap.add_argument("model_dir", type=Path, help="folder holding the embedding model's files")
    ap.add_argument("emb_dir", type=Path, help="folder for the cached embeddings")
    ap.add_argument("--rule-results", type=Path, help="the rule check's results JSON, to cross-check")
    ap.add_argument("--out", type=Path, help="write the results as JSON here")
    args = ap.parse_args()
    t_start = time.time()

    models = model_names(args.data_dir)
    gpt4o = models.index("openai-gpt-4o")
    data = {sp: load_split(args.data_dir, sp, models) for sp in SPLITS}

    # embeddings
    args.emb_dir.mkdir(parents=True, exist_ok=True)
    box: dict = {}
    emb, lens, meta, texts = {}, {}, {}, {}
    t_emb = time.time()
    for sp in SPLITS:
        keys, texts[sp] = load_prompts(args.data_dir, sp)
        if not np.array_equal(keys, data[sp]["key"]):
            sys.exit(f"{sp}: question order differs between the two readers")
        emb[sp], lens[sp], meta[sp] = get_embeddings(sp, keys, texts[sp], args.emb_dir, box, args.model_dir)
    embed_seconds = time.time() - t_emb

    # padding check: re-embed some test questions one at a time
    if "e" not in box:
        box["e"] = Embedder(args.model_dir)
    one_by_one = box["e"].encode(texts["test"][:SAME_ORDER_CHECK], batch=1)
    pad_diff = float(np.abs(one_by_one - emb["test"][:SAME_ORDER_CHECK]).max())
    print(f"padding check: max abs difference {pad_diff:.2e} over {SAME_ORDER_CHECK} test questions")

    truncation = {}
    for sp in SPLITS:
        over = lens[sp] > MAX_TOKENS
        by_src = {}
        for src in sorted(set(data[sp]["source"])):
            m = data[sp]["source"] == src
            by_src[src] = [int(over[m].sum()), int(m.sum())]
        truncation[sp] = {"questions": int(len(over)), "truncated": int(over.sum()),
                          "median_word_pieces": float(np.median(lens[sp])),
                          "by_source_truncated_of_total": by_src}
    print(json.dumps({sp: {k: v for k, v in truncation[sp].items() if k != "by_source_truncated_of_total"}
                      for sp in SPLITS}))

    tr, va, te = data["train"], data["validation"], data["test"]
    tr_tok = tr["tin"] + tr["tout"]
    va_tok = va["tin"] + va["tout"]
    te_tok = te["tin"] + te["tout"]
    kmax = max(KS)
    t_knn = time.time()
    va_nb, va_sim = top_neighbours(emb["validation"], emb["train"], kmax)
    te_nb, te_sim = top_neighbours(emb["test"], emb["train"], kmax)
    knn_seconds = time.time() - t_knn

    # baselines chosen on training, as in the rule check
    single_i = pick_best(tr["score"].mean(axis=0), tr_tok.mean(axis=0))
    choice = {}
    for src in sorted(set(tr["source"])):
        m = tr["source"] == src
        choice[src] = pick_best(tr["score"][m].mean(axis=0), tr_tok[m].mean(axis=0))

    # choose k on validation only
    vrows = np.arange(va["n"])
    va_rule = np.array([choice.get(s, single_i) for s in va["source"]])
    va_top = va["score"].max(axis=1)
    k_table = []
    for k in KS:
        pick = route(va_nb, k, tr["score"], tr_tok)
        k_table.append({"k": k, "validation_mean_score": float(va["score"][vrows, pick].mean()),
                        "validation_mean_tokens": float(va_tok[vrows, pick].mean())})
    best_val = max(r["validation_mean_score"] for r in k_table)
    k_chosen = min(r["k"] for r in k_table if r["validation_mean_score"] >= best_val - TOL)
    validation = {
        "by_k": k_table,
        "k_chosen": k_chosen,
        "best_possible_mean_score": float(va_top.mean()),
        "best_single_mean_score": float(va["score"][:, single_i].mean()),
        "rule_mean_score": float(va["score"][vrows, va_rule].mean()),
    }
    print(json.dumps(validation, indent=1))

    # test, once
    n = te["n"]
    rows = np.arange(n)
    is_best = te["score"] == te["score"].max(axis=1, keepdims=True)
    oracle_idx = np.argmin(np.where(is_best, te_tok, np.inf), axis=1)
    single_idx = np.full(n, single_i)
    rule_idx = np.array([choice.get(s, single_i) for s in te["source"]])
    knn_idx = route(te_nb, k_chosen, tr["score"], tr_tok)

    def pick_cols(idx: np.ndarray) -> tuple:
        return (te["score"][rows, idx], te_tok[rows, idx], te["tin"][rows, idx], te["tout"][rows, idx])

    per_q = {
        "best_possible": pick_cols(oracle_idx),
        "best_single": pick_cols(single_idx),
        "rule": pick_cols(rule_idx),
        "knn_router": pick_cols(knn_idx),
        "random": (te["score"].mean(axis=1), te_tok.mean(axis=1), te["tin"].mean(axis=1), te["tout"].mean(axis=1)),
    }
    choosers = {
        k: {"mean_score": float(v[0].mean()), "mean_tokens": float(v[1].mean()),
            "mean_input_tokens": float(v[2].mean()), "mean_output_tokens": float(v[3].mean())}
        for k, v in per_q.items()
    }

    # cross-check the four shared choosers against the rule check's stored results
    cross = None
    if args.rule_results:
        old = json.loads(args.rule_results.read_text())
        cross = {}
        for k in ("best_possible", "best_single", "rule", "random"):
            for f in ("mean_score", "mean_tokens"):
                d = abs(old["choosers"][k][f] - choosers[k][f])
                cross[f"{k}.{f}"] = d
                if d > 1e-9:
                    sys.exit(f"cross-check failed: {k} {f} differs from the rule check by {d}")
        cross = {"max_abs_difference": max(cross.values()), "items_compared": len(cross)}
        print(f"cross-check with the rule check: {cross}")

    o, s, r, q = (per_q[c][0] for c in ("best_possible", "best_single", "rule", "knn_router"))
    rng = np.random.default_rng(SEED)
    boot = {"knn_minus_single": [], "knn_minus_rule": [], "best_possible_minus_knn": [],
            "share_closed": [], "rule_minus_single": []}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        qi, si, ri, oi = q[i].mean(), s[i].mean(), r[i].mean(), o[i].mean()
        boot["knn_minus_single"].append(qi - si)
        boot["knn_minus_rule"].append(qi - ri)
        boot["best_possible_minus_knn"].append(oi - qi)
        boot["share_closed"].append((qi - si) / (oi - si))
        boot["rule_minus_single"].append(ri - si)
    gap = {
        "best_possible_minus_single": float(o.mean() - s.mean()),
        "knn_minus_single": float(q.mean() - s.mean()),
        "knn_minus_single_95": ci(boot["knn_minus_single"]),
        "knn_minus_rule": float(q.mean() - r.mean()),
        "knn_minus_rule_95": ci(boot["knn_minus_rule"]),
        "best_possible_minus_knn": float(o.mean() - q.mean()),
        "best_possible_minus_knn_95": ci(boot["best_possible_minus_knn"]),
        "share_closed": float((q.mean() - s.mean()) / (o.mean() - s.mean())),
        "share_closed_95": ci(boot["share_closed"]),
        "rule_share_closed": float((r.mean() - s.mean()) / (o.mean() - s.mean())),
        "rule_minus_single_95_same_redraws": ci(boot["rule_minus_single"]),
    }

    counts = np.bincount(knn_idx, minlength=len(models))
    picks = {m: {"questions": int(c), "share": float(c / n)} for m, c in zip(models, counts)}

    # which source labels the chosen neighbours carry, per test source
    nb_labels = tr["source"][te_nb[:, :k_chosen]]

    sources = []
    for src in sorted(set(te["source"])):
        m = te["source"] == src
        mtr = tr["source"] == src
        top_pick = np.bincount(knn_idx[m], minlength=len(models))
        labs, cnt = np.unique(nb_labels[m], return_counts=True)
        top3 = np.argsort(-cnt, kind="stable")[:3]
        sources.append({
            "source": src,
            "test_questions": int(m.sum()),
            "rule_choice": models[choice[src]],
            "rule_test_mean_score": float(r[m].mean()),
            "knn_test_mean_score": float(q[m].mean()),
            "single_test_mean_score": float(s[m].mean()),
            "best_possible_test_mean_score": float(o[m].mean()),
            "knn_most_picked": models[int(top_pick.argmax())],
            "knn_most_picked_share": float(top_pick.max() / m.sum()),
            "knn_share_of_gain_over_single": float((q[m] - s[m]).sum() / (q - s).sum()),
            "neighbours_top_labels_share": {str(labs[i]): float(cnt[i] / cnt.sum()) for i in top3},
            "train_mean_score_by_model": dict(zip(models, map(float, tr["score"][mtr].mean(axis=0)))),
        })

    # how close the neighbours are, and exact repeats of a question's text
    train_texts = set(texts["train"])
    exact = np.array([t in train_texts for t in texts["test"]])
    exact_by_src = {src: int(exact[te["source"] == src].sum()) for src in sorted(set(te["source"]))}
    neighbours = {
        "test_nearest_similarity_median": float(np.median(te_sim[:, 0])),
        "test_nearest_similarity_share_at_least_0.99": float(np.mean(te_sim[:, 0] >= 0.99)),
        "test_kth_similarity_median": float(np.median(te_sim[:, k_chosen - 1])),
        "test_text_also_in_train": int(exact.sum()),
        "test_text_also_in_train_by_source": {k: v for k, v in exact_by_src.items() if v},
        "test_text_also_in_train_mean_knn_score": float(q[exact].mean()) if exact.any() else None,
        "test_text_also_in_train_mean_single_score": float(s[exact].mean()) if exact.any() else None,
    }
    print(json.dumps(neighbours, indent=1))

    behaviour = {
        "knn_differs_from_single_share": float(np.mean(knn_idx != single_i)),
        "knn_differs_from_rule_share": float(np.mean(knn_idx != rule_idx)),
        "knn_pick_earns_top_score_share": float(np.mean(q == te["score"].max(axis=1))),
        "single_earns_top_score_share": float(np.mean(s == te["score"].max(axis=1))),
        "rule_earns_top_score_share": float(np.mean(r == te["score"].max(axis=1))),
    }

    import torch
    import transformers

    results = {
        "seed": SEED,
        "bootstrap_resamples": N_BOOT,
        "embedding_model": {"id": MODEL_ID, "revision": MODEL_REVISION, "max_tokens": MAX_TOKENS,
                            "pooling": "mean over word pieces, then unit length"},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "numpy": np.__version__,
                        "torch_threads": torch.get_num_threads()},
        "models": models,
        "best_single_model": models[single_i],
        "ks_tried": list(KS),
        "validation": validation,
        "k_chosen": k_chosen,
        "truncation": truncation,
        "padding_check_max_abs_difference": pad_diff,
        "embedding_cache": {sp: {k: meta[sp].get(k) for k in ("embed_seconds", "emb_sha256", "keys_sha256")}
                            for sp in SPLITS},
        "cross_check_with_rule_check": cross,
        "test_choosers": choosers,
        "gap": gap,
        "behaviour": behaviour,
        "knn_pick_counts_test": picks,
        "neighbours": neighbours,
        "per_source_test": sources,
        "seconds": {"embedding_this_run": round(embed_seconds, 1), "neighbour_search": round(knn_seconds, 1),
                    "total": round(time.time() - t_start, 1)},
    }
    print(json.dumps({k: results[k] for k in ("k_chosen", "test_choosers", "gap", "behaviour", "seconds")},
                     indent=1))
    for row in sources:
        print(row)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
