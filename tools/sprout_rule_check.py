#!/usr/bin/env python3
"""Rule check on SPROUT's stored scores (request 211). No model runs.

SPROUT (CARROT-LLM-Routing/SPROUT on Hugging Face) holds text questions, each
answered by 13 language models, with every answer scored and its tokens
counted. This script asks how much of the gap between the best single model
and the best possible choice a simple rule closes. The rule picks, for each
source dataset, the model with the highest mean training score.

Choosers, all evaluated on the test split only:
  a. best possible: per question, the model with the best score; among ties,
     the one with the fewest tokens (input plus output); among remaining
     ties, the first model in the file's column order.
  b. best single model: the model with the highest mean training score.
  c. the rule: per source dataset, the model with the highest mean training
     score on that source's training questions.
  d. random model: the average over the 13 models.
Ties in b and c go to the model with fewer mean training tokens.
The validation split is only counted, never used to choose anything.

Run (data folder outside every repository, script outside the data folder):
  uvx --with pandas --with pyarrow --with numpy python -I \
      tools/sprout_rule_check.py ~/data/sprout \
      --out records/sprout_rule_check_12-14-2026-rev01_results.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261214
N_BOOT = 2000
FIELDS = ("score", "num_input_tokens", "num_output_tokens")
SPLITS = ("train", "validation", "test")


def model_names(data_dir: Path) -> list[str]:
    """Return the model columns: every struct column of the test file."""
    first = sorted((data_dir / "data").glob("test-*.parquet"))[0]
    schema = pq.ParquetFile(first).schema_arrow
    return [f.name for f in schema if pa.types.is_struct(f.type)]


def load_split(data_dir: Path, split: str, models: list[str]) -> dict:
    """Read only the numeric fields and the source labels of one split."""
    files = sorted((data_dir / "data").glob(f"{split}-*.parquet"))
    if not files:
        sys.exit(f"no files for split {split} in {data_dir / 'data'}")
    cols = ["key", "dataset", "dataset_level"] + [
        f"{m}.{x}" for m in models for x in FIELDS
    ]
    parts = [pq.ParquetFile(f).read(columns=cols).flatten() for f in files]
    table = pa.concat_tables(parts)
    df = table.to_pandas()

    def stack(field: str) -> np.ndarray:
        return np.column_stack([df[f"{m}.{field}"].to_numpy(dtype=float) for m in models])

    return {
        "n": len(df),
        "key": df["key"].to_numpy(),
        "source": df["dataset"].astype(str).to_numpy(),
        "level": df["dataset_level"].astype(str).to_numpy(),
        "score": stack("score"),
        "tin": stack("num_input_tokens"),
        "tout": stack("num_output_tokens"),
    }


def pick_best(mean_score: np.ndarray, mean_tokens: np.ndarray) -> int:
    """Index of the highest mean score; ties go to fewer mean tokens."""
    best = np.flatnonzero(mean_score == mean_score.max())
    return int(best[np.argmin(mean_tokens[best])])


def describe(split: dict, models: list[str]) -> dict:
    s = split["score"]
    vals, counts = np.unique(s[~np.isnan(s)], return_counts=True)
    return {
        "rows": split["n"],
        "unique_keys": int(len(set(split["key"]))),
        "missing_scores": int(np.isnan(s).sum()),
        "missing_tokens": int(np.isnan(split["tin"]).sum() + np.isnan(split["tout"]).sum()),
        "score_min": float(np.nanmin(s)),
        "score_max": float(np.nanmax(s)),
        "distinct_score_values": int(len(vals)),
        "score_value_counts": {f"{v:g}": int(c) for v, c in zip(vals[:20], counts[:20])},
        "sources": int(len(set(split["source"]))),
        "input_tokens_differ_across_models_share": float(
            np.mean(np.nanmax(split["tin"], axis=1) != np.nanmin(split["tin"], axis=1))
        ),
    }


JUDGE_RE = re.compile(r'"correctness_score"\s*:\s*([0-9.]+)')


def judge_agreement(data_dir: Path, models: list[str]) -> dict:
    """On the test split, compare each stored score with the number the
    judge wrote in its reply ("correctness_score")."""
    f = sorted((data_dir / "data").glob("test-*.parquet"))[0]
    cols = [f"{m}.{x}" for m in models for x in ("score", "judge_response")]
    df = pq.ParquetFile(f).read(columns=cols).flatten().to_pandas()
    found = equal = total = 0
    for m in models:
        for score, reply in zip(df[f"{m}.score"], df[f"{m}.judge_response"]):
            total += 1
            hit = JUDGE_RE.search(str(reply))
            if hit:
                found += 1
                try:
                    equal += abs(float(hit.group(1)) - score) < 1e-9
                except ValueError:
                    pass
    return {"answers": total, "reply_has_correctness_score": found, "score_equals_it": equal}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data_dir", type=Path, help="folder holding data/*.parquet")
    ap.add_argument("--out", type=Path, help="write the results as JSON here")
    args = ap.parse_args()

    models = model_names(args.data_dir)
    print(f"models ({len(models)}): {', '.join(models)}")
    data = {sp: load_split(args.data_dir, sp, models) for sp in SPLITS}
    checks = {sp: describe(data[sp], models) for sp in SPLITS}
    for sp in SPLITS:
        print(f"{sp}: {json.dumps(checks[sp])}")
    overlap = set(data["train"]["key"]) & set(data["test"]["key"])
    print(f"keys shared by train and test: {len(overlap)}")
    judge = judge_agreement(args.data_dir, models)
    print(f"judge agreement on test: {json.dumps(judge)}")

    tr, te = data["train"], data["test"]
    if np.isnan(tr["score"]).any() or np.isnan(te["score"]).any():
        sys.exit("missing scores in train or test: decide how to treat them first")
    tr_tok = tr["tin"] + tr["tout"]
    te_tok = te["tin"] + te["tout"]
    n = te["n"]
    rows = np.arange(n)

    # a. best possible, per test question
    is_best = te["score"] == te["score"].max(axis=1, keepdims=True)
    oracle_idx = np.argmin(np.where(is_best, te_tok, np.inf), axis=1)

    # b. best single model, chosen on training means
    single = pick_best(tr["score"].mean(axis=0), tr_tok.mean(axis=0))
    single_idx = np.full(n, single)

    # c. the rule: best training model per source dataset
    choice = {}
    for src in sorted(set(tr["source"])):
        m = tr["source"] == src
        choice[src] = pick_best(tr["score"][m].mean(axis=0), tr_tok[m].mean(axis=0))
    unseen = sorted(set(te["source"]) - set(choice))
    rule_idx = np.array([choice.get(s, single) for s in te["source"]])

    per_q = {
        "best_possible": (te["score"][rows, oracle_idx], te_tok[rows, oracle_idx],
                          te["tin"][rows, oracle_idx], te["tout"][rows, oracle_idx]),
        "best_single": (te["score"][rows, single_idx], te_tok[rows, single_idx],
                        te["tin"][rows, single_idx], te["tout"][rows, single_idx]),
        "rule": (te["score"][rows, rule_idx], te_tok[rows, rule_idx],
                 te["tin"][rows, rule_idx], te["tout"][rows, rule_idx]),
        "random": (te["score"].mean(axis=1), te_tok.mean(axis=1),
                   te["tin"].mean(axis=1), te["tout"].mean(axis=1)),
    }
    choosers = {
        k: {"mean_score": float(v[0].mean()), "mean_tokens": float(v[1].mean()),
            "mean_input_tokens": float(v[2].mean()), "mean_output_tokens": float(v[3].mean())}
        for k, v in per_q.items()
    }

    o, s, r = per_q["best_possible"][0], per_q["best_single"][0], per_q["rule"][0]
    share = (r.mean() - s.mean()) / (o.mean() - s.mean())
    rng = np.random.default_rng(SEED)
    boot_rs, boot_or, boot_share = [], [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        rs = r[i].mean() - s[i].mean()
        os_ = o[i].mean() - s[i].mean()
        boot_rs.append(rs)
        boot_or.append(o[i].mean() - r[i].mean())
        boot_share.append(rs / os_)

    def ci(x: list[float]) -> list[float]:
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    gap = {
        "rule_minus_single": float(r.mean() - s.mean()),
        "rule_minus_single_95": ci(boot_rs),
        "best_possible_minus_rule": float(o.mean() - r.mean()),
        "best_possible_minus_rule_95": ci(boot_or),
        "best_possible_minus_single": float(o.mean() - s.mean()),
        "share_closed": float(share),
        "share_closed_95": ci(boot_share),
    }

    sources = []
    for src in sorted(set(tr["source"]) | set(te["source"])):
        mtr, mte = tr["source"] == src, te["source"] == src
        c = choice.get(src, single)
        sources.append({
            "source": src,
            "train_questions": int(mtr.sum()),
            "test_questions": int(mte.sum()),
            "rule_choice": models[c],
            "rule_test_mean_score": float(te["score"][mte, c].mean()) if mte.any() else None,
            "single_test_mean_score": float(te["score"][mte, single].mean()) if mte.any() else None,
            "best_possible_test_mean_score": float(o[mte].mean()) if mte.any() else None,
        })

    # where the rule's gain over the best single model comes from
    total_gain = float((r - s).sum())
    for row in sources:
        mte = te["source"] == row["source"]
        row["share_of_rule_gain"] = float((r[mte] - s[mte]).sum() / total_gain) if total_gain else None

    # how reachable the best possible score is
    top = te["score"].max(axis=1, keepdims=True)
    ceiling = {
        "mean_models_tied_at_top": float((te["score"] == top).sum(axis=1).mean()),
        "share_all_13_tied": float(np.mean((te["score"] == top).all(axis=1))),
        "share_some_model_scores_1": float(np.mean(top[:, 0] == 1.0)),
        "share_best_single_already_top": float(np.mean(s == top[:, 0])),
    }
    print(json.dumps(ceiling, indent=1))

    oracle_counts = np.bincount(oracle_idx, minlength=len(models))
    results = {
        "seed": SEED,
        "bootstrap_resamples": N_BOOT,
        "models": models,
        "checks": checks,
        "train_test_shared_keys": len(overlap),
        "judge_agreement_test": judge,
        "best_single_model": models[single],
        "train_mean_score_by_model": dict(zip(models, map(float, tr["score"].mean(axis=0)))),
        "test_mean_score_by_model": dict(zip(models, map(float, te["score"].mean(axis=0)))),
        "test_mean_tokens_by_model": dict(zip(models, map(float, te_tok.mean(axis=0)))),
        "best_possible_pick_counts": dict(zip(models, map(int, oracle_counts))),
        "rule_differs_from_single_share": float(np.mean(rule_idx != single)),
        "sources_unseen_in_train": unseen,
        "choosers": choosers,
        "gap": gap,
        "ceiling": ceiling,
        "per_source": sources,
    }
    print(json.dumps({k: results[k] for k in ("best_single_model", "choosers", "gap")}, indent=1))
    for row in sources:
        print(row)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
