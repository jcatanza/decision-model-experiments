"""Fit batch 5's head-only decision model on the laptop from a run's saved numbers, and score it.

From the repository root, with the run's folder copied from Google Drive:

    uvx --offline --with numpy --with matplotlib --with torch --with codecarbon==3.3.3 \\
        python -I decision_model/fit_poker_heads.py --run <the run's folder> \\
        --rows runs/batch5/rows_pokerbench_batch5.jsonl --out <folder>

The run's folder is the trial's folder or part 1's, which holds head_only/, or head_only/ itself.
Its numbers/ folder holds Qwen3.5-4B's hidden numbers at the prompt's last word piece at eight
layers, for every row the run trained on and scored, with index.json naming each row.

For every layer it fits one head with poker_build.train_head on the training rows alone: one weight
per hidden number for each of the seven kinds of move, plus seven offsets. A 5-fold cross-check
within the training rows, dealt by seed 3407, picks each head's shrinkage strength, and the layer
with the lowest cross-check loss is the head-only model. Only then is every head scored on the
validation rows: exact match and action accuracy, overall, pre-flop, post-flop and by the solver's
kind of move. Those scores choose nothing. The trial's head trains on the 200 trial rows and scores
the first 50 validation rows, as the trial's LoRA runs did; the full run's trains on the 5,440
training rows and scores all 3,300. No language model runs, and nothing reads PokerBench's
evaluation split.

Beside the heads, comparison.json scores the untrained letter design (the run's
predictions_untrained.jsonl) and the most-common-move rule on the same validation rows. Each head's
predictions and weights go into heads/, and exact_match_by_layer.png plots the layers. CodeCarbon,
if installed, estimates the fitting's energy into codecarbon_fitting.csv; without it the comparison
says so.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from decision_model import fit_frozen_heads as ff  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import own_build as ob  # noqa: E402
from decision_model import poker_build as pb  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402

SEED = pb.DRAW_SEED  # deals the training rows into the cross-check's folds
HEAD_ONLY = "head_only"
NUMBERS = "numbers"
UNTRAINED = "predictions_untrained.jsonl"
CODECARBON_PROJECT = "decision_model_batch5_fitting"


# ---------------------------------------------------------------------------- the saved numbers


def head_only_folder(run):
    """The head-only run's folder: run itself if it holds numbers/index.json, else run/head_only."""
    run = Path(run)
    for folder in (run, run / HEAD_ONLY):
        if (folder / NUMBERS / "index.json").is_file():
            return folder
    raise ValueError(f"{run} holds no {NUMBERS}/index.json, and no {HEAD_ONLY}/{NUMBERS}/index.json")


def expected_rows(rows, parts):
    """The rows a run records, in the notebook's order, from the parts it recorded: the trial's
    trial rows and its first validation rows, or the full run's training and validation rows.
    Returns the training part's name and the rows."""
    found = set(parts)
    if found == {"trial", "validation"}:
        return "trial", pb.chosen_rows(rows, "trial") + pb.chosen_rows(rows, "validation", limit=pb.TRIAL_VALIDATION_ROWS)
    if found == {"train", "validation"}:
        return "train", pb.chosen_rows(rows, "train") + pb.chosen_rows(rows, "validation")
    raise ValueError(f"the recorded parts are {sorted(found)}; a trial records trial and validation rows, "
                     "a full run train and validation rows")


def read_numbers(folder, rows, rows_sha256):
    """The run's index.json, checked against the rows file: the same rows file, the pinned model,
    no row twice, and exactly the rows the notebook records, in its order and with their parts.
    Returns the index, the training part's name and the recorded rows."""
    index = lr.read_json(Path(folder) / NUMBERS / "index.json")
    if index.get("rows_sha256") != rows_sha256:
        raise ValueError(f"the rows file's SHA-256 is {rows_sha256}; the run read {index.get('rows_sha256')}")
    model = lr.MODELS["4B"]
    if (index.get("model"), index.get("repo"), index.get("revision")) != ("4B", model["repo"], model["revision"]):
        raise ValueError(f"the numbers come from {index.get('repo')} at {index.get('revision')}, not the pinned 4B model")
    keys, parts, pieces = index["keys"], index["parts"], index["word_pieces"]
    if not len(keys) == len(parts) == len(pieces) == index["rows"]:
        raise ValueError(f"index.json lists {len(keys)} keys, {len(parts)} parts and {len(pieces)} word-piece counts "
                         f"for {index['rows']} rows")
    if len(set(keys)) != len(keys):
        raise ValueError("a row appears twice among the recorded numbers")
    training_part, recorded = expected_rows(rows, parts)
    if keys != [row["key"] for row in recorded]:
        raise ValueError(f"the recorded rows are not the {len(recorded)} rows the notebook records, in its order")
    if parts != [row["part"] for row in recorded]:
        raise ValueError("a recorded row's part differs from the rows file's")
    if not index["layers"]:
        raise ValueError("index.json lists no layers")
    if sorted(index["layers"]) != sorted(int(layer) for layer in index["files"]):
        raise ValueError(f"index.json lists layers {index['layers']} and files for {sorted(index['files'])}")
    return index, training_part, recorded


def check_layers(folder, index):
    """Every layer's file checked before any fitting, so a bad copy stops the command at once."""
    for layer in index["layers"]:
        load_layer(folder, index, layer)


def load_layer(folder, index, layer):
    """One layer's numbers as a float32 array, after checking the file's SHA-256, type, shape and
    that every number is finite."""
    import numpy as np

    record = index["files"][str(layer)]
    path = Path(folder) / NUMBERS / record["file"]
    found = rm.sha256_file(path)
    if found != record["sha256"]:
        raise ValueError(f"{path}: SHA-256 {found}, index.json says {record['sha256']}")
    array = np.load(path, allow_pickle=False)
    if array.dtype != np.float32 or list(array.shape) != record["shape"] or array.shape[0] != index["rows"]:
        raise ValueError(f"{path}: {array.dtype} {list(array.shape)}, index.json says float32 {record['shape']}")
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: a number that is not finite")
    return array


# ---------------------------------------------------------------------------- one head


def move_scores(kind_scores, moves):
    """Each listed move's score: its kind's score, or minus infinity for all in, which has no kind.
    poker_build.prediction's softmax then gives each move move_probs_from_kinds' probability."""
    kinds = pb.kinds_of(moves)
    if all(kind is None for kind in kinds):
        raise ValueError(f"no listed move has a kind: {moves}")
    return [float("-inf") if kind is None else kind_scores[pb.KINDS.index(kind)] for kind in kinds]


def fit_layer(features, examples, train, held, word_pieces, *, seed=SEED, strengths=ob.HEAD_STRENGTHS,
              folds=ob.HEAD_FOLDS, iterations=ob.HEAD_ITERATIONS):
    """Fit one head on the training rows' numbers and score the validation rows.

    Returns the head, the validation predictions in the notebook's format, and the fit's times and
    counts. Only the training rows' numbers and answers reach the fitting."""
    import torch

    if not train or not held:
        raise ValueError(f"{len(train)} training rows and {len(held)} validation rows: need both")
    x = torch.as_tensor(features, dtype=torch.float32)
    masks = [pb.kind_mask(examples[i]["moves"]) for i in train]
    gold = [pb.gold_kind(examples[i]) for i in train]
    wall, processor = time.perf_counter(), time.process_time()
    head = pb.train_head(x[train], masks, gold, seed=seed, strengths=strengths, folds=folds, iterations=iterations)
    times = {"wall seconds, fitting": time.perf_counter() - wall, "processor seconds, fitting": time.process_time() - processor}
    began = time.perf_counter()
    kind_scores = pb.head_kind_scores(head, x[held])
    seconds = (time.perf_counter() - began) / len(held)
    predictions = [
        pb.prediction(examples[i], move_scores(scores, examples[i]["moves"]), seconds, word_pieces[i])
        for i, scores in zip(held, kind_scores)
    ]
    times["wall seconds, scoring the validation rows"] = seconds * len(held)
    counts = {"training rows": len(train), "validation rows": len(held), "hidden numbers": int(x.shape[1])}
    return head, predictions, times | counts


def head_record(head):
    """The fitted head as plain lists, for head.json."""
    return {
        "kinds": list(head["kinds"]),
        "weight": head["weight"].tolist(),
        "bias": head["bias"].tolist(),
        "mean": head["mean"].tolist(),
        "std": head["std"].tolist(),
        "strength": head["strength"],
        "strength at an end of the range": head["strength at an end of the range"],
        "cross-check loss by strength": head["cross-check loss by strength"],
        "folds": head["folds"],
        "weights": head["weights"],
    }


# ---------------------------------------------------------------------------- every layer


def fit_all(folder, index, examples, train, held, out_dir, *, seed=SEED, strengths=ob.HEAD_STRENGTHS,
            folds=ob.HEAD_FOLDS, iterations=ob.HEAD_ITERATIONS, log=print):
    """Fit and score one head per recorded layer; write each head's predictions and weights into
    out_dir/heads."""
    heads_dir = Path(out_dir) / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)
    heads = []
    for layer in index["layers"]:
        features = load_layer(folder, index, layer)
        head, predictions, facts = fit_layer(features, examples, train, held, index["word_pieces"], seed=seed,
                                             strengths=strengths, folds=folds, iterations=iterations)
        del features
        name = f"layer{layer:02d}"
        losses = head["cross-check loss by strength"]
        if not all(math.isfinite(loss) for loss in losses.values()):
            raise ValueError(f"{name}: a cross-check loss that is not a number, {losses}; the fit diverged")
        rm.write_jsonl(heads_dir / f"{name}_predictions.jsonl", predictions)
        rm.write_json(heads_dir / f"{name}_head.json", head_record(head))
        scores = pb.accuracy_summary(predictions)
        heads.append({
            "head": name,
            "layer": layer,
            "strength": head["strength"],
            "strength at an end of the range": head["strength at an end of the range"],
            "cross-check loss": ff.cross_check_loss(head),
            "cross-check loss by strength": head["cross-check loss by strength"],
            "weights": head["weights"],
            "exact match": scores["all"]["exact match"],
            "action accuracy": scores["all"]["action accuracy"],
            "validation scores": scores,
            "predictions SHA-256": rm.sha256_file(heads_dir / f"{name}_predictions.jsonl"),
            **facts,
        })
        log(f"{name}: strength {head['strength']:g}, cross-check loss {ff.cross_check_loss(head):.4f}, "
            f"exact match {scores['all']['exact match']:.4f} on {len(held)} validation rows, "
            f"{facts['wall seconds, fitting']:.1f} s")
    return heads


def best_layer(heads):
    """The head with the lowest cross-check loss within the training rows; a tie goes to the earlier
    layer. The validation scores take no part."""
    return min(heads, key=lambda head: (head["cross-check loss"], head["layer"]))


def untrained_scores(folder, held_examples):
    """The untrained letter design's scores on the same validation rows, from the run's
    predictions_untrained.jsonl; None if the run wrote none. Each line must hold its row's key,
    moves and gold answer as the rows file gives them."""
    path = Path(folder) / UNTRAINED
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as handle:
        predictions = [json.loads(line) for line in handle if line.strip()]
    found = [(p["key"], list(p["moves"]), p["gold_index"]) for p in predictions]
    expected = [(e["key"], list(e["moves"]), e["gold_index"]) for e in held_examples]
    if found != expected:
        raise ValueError(f"{path}: its rows, moves or gold answers are not the validation rows the numbers hold, "
                         "in their order")
    return {"file SHA-256": rm.sha256_file(path), **pb.accuracy_summary(predictions)}


def rule_scores(examples, train, held, word_pieces):
    """The most-common-move rule on the validation rows: the listed move whose kind the solver chose
    most often among the training rows."""
    counts = pb.kind_counts([examples[i] for i in train])
    predictions = []
    for i in held:
        choice = pb.rule_choice(examples[i]["moves"], counts)
        scores = [0.0 if j == choice else float("-inf") for j in range(len(examples[i]["moves"]))]
        predictions.append(pb.prediction(examples[i], scores, 0.0, word_pieces[i]))
    return {"counts of the solver's kinds, training rows": {kind: counts.get(kind, 0) for kind in pb.KINDS},
            **pb.accuracy_summary(predictions)}


def colab_run(folder):
    """The head-only run's own time, cost and card energy on Colab, from its metrics.json."""
    path = Path(folder) / "metrics.json"
    if not path.is_file():
        return None
    metrics = lr.read_json(path)
    whole = metrics.get("this run, all phases") or {}
    return {
        "seconds": whole.get("seconds"),
        "compute units": whole.get("compute_units"),
        "usd": whole.get("usd"),
        "card_wh, counter": whole.get("card_wh, counter"),
        "card_wh, power trace": whole.get("card_wh, power trace"),
        "card peak bytes, every call": metrics.get("card peak bytes, every call"),
        "phase seconds": {name: phase.get("seconds") for name, phase in (metrics.get("phases") or {}).items()},
    }


def compare(heads, *, index, training_part, rows_sha256, train, held, untrained, rule, fitting, colab,
            strengths=ob.HEAD_STRENGTHS, folds=ob.HEAD_FOLDS, iterations=ob.HEAD_ITERATIONS):
    """comparison.json's content. strengths, folds and iterations are the ones fit_all used."""
    best = best_layer(heads)
    warnings = [
        f"layer {head['layer']}'s strength {head['strength']:g} is at an end of the range {min(strengths):g} to "
        f"{max(strengths):g}" + (", and the cross-check chose this layer" if head is best else "")
        for head in heads if head["strength at an end of the range"]
    ]
    return {
        "rows file SHA-256": rows_sha256,
        "model": {key: index[key] for key in ("repo", "revision", "loaded as")},
        "layer meaning": index.get("layer meaning"),
        "training part": training_part,
        "training rows": len(train),
        "validation rows": len(held),
        "seed for the folds": SEED,
        "strengths": list(strengths),
        "folds": folds,
        "iterations": iterations,
        "kinds": list(pb.KINDS),
        "how the layer is chosen": "the lowest cross-check loss within the training rows; the validation rows only score",
        "heads": heads,
        "head only, the layer the cross-check chose": {
            key: best[key] for key in ("layer", "strength", "cross-check loss", "exact match", "action accuracy",
                                       "validation scores", "weights")
        },
        "untrained letter design": untrained,
        "most-common-move rule": rule,
        "Colab run, head only": colab,
        "fitting": fitting,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------- the plot


def plot_layers(comparison, path):
    """Exact match on the validation rows by layer, with the untrained letter design and the
    most-common-move rule as dashed lines; the layer the cross-check chose is ringed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    points = sorted((head["layer"], head["exact match"]) for head in comparison["heads"])
    ax.plot([p[0] for p in points], [p[1] for p in points], color="#55A868", marker="o", linewidth=1.4, markersize=4,
            label="head only, by layer")
    chosen = comparison["head only, the layer the cross-check chose"]
    ax.scatter([chosen["layer"]], [chosen["exact match"]], s=110, facecolors="none", edgecolors="#55A868", zorder=4)
    for key, label, colour in (("untrained letter design", "untrained letter design", "#8C8C8C"),
                               ("most-common-move rule", "most-common-move rule", "#8172B2")):
        block = comparison.get(key)
        if block and block["all"]["exact match"] is not None:
            level = block["all"]["exact match"]
            ax.axhline(level, color=colour, linestyle="--", linewidth=1)
            ax.annotate(label, (0.01, level), xycoords=("axes fraction", "data"), xytext=(0, 2),
                        textcoords="offset points", va="bottom", ha="left", fontsize=8, color=colour)
    ax.set_xlabel("Layer whose numbers the head reads")
    ax.set_ylabel("Exact match, validation rows")
    ax.set_ylim(0, 1)
    ax.set_title(f"Head only on Qwen3.5-4B, trained on {comparison['training rows']} {comparison['training part']} rows, "
                 f"scored on {comparison['validation rows']} validation rows\n"
                 "(ringed: the layer the cross-check within the training rows chose)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- the command


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the trial's or part 1's folder from Google Drive, or its head_only/")
    ap.add_argument("--rows", required=True, help="batch 5's rows file")
    ap.add_argument("--out", required=True, help="folder for the comparison, the heads and the plot")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if (out / "comparison.json").exists() or any((out / "heads").glob("*")):
        ap.error(f"{out} already holds a fit; choose a new --out folder")
    # Every input is checked before the fitting starts, so a bad one stops the command at once.
    try:
        rows = pb.read_rows(args.rows)
        pb.check_rows(rows, pb.PART_SIZES)
        rows_sha256 = rm.sha256_file(args.rows)
        folder = head_only_folder(args.run)
        index, training_part, recorded = read_numbers(folder, rows, rows_sha256)
        check_layers(folder, index)
        examples = pb.examples(recorded)
        train = [i for i, example in enumerate(examples) if example["part"] == training_part]
        held = [i for i, example in enumerate(examples) if example["part"] == "validation"]
        untrained = untrained_scores(folder, [examples[i] for i in held])
    except (ValueError, KeyError) as error:
        ap.error(f"{type(error).__name__}: {error}")
    out.mkdir(parents=True, exist_ok=True)

    tracker, reason = ff.start_codecarbon(out, project_name=CODECARBON_PROJECT)
    wall, processor = time.perf_counter(), time.process_time()
    try:
        heads = fit_all(folder, index, examples, train, held, out)
    finally:  # stop the tracker even if a fit fails, so its record covers what ran
        wall, processor = time.perf_counter() - wall, time.process_time() - processor
        codecarbon = None
        if tracker is not None:
            codecarbon, reason = ff.stop_codecarbon(tracker)
    comparison = compare(
        heads, index=index, training_part=training_part, rows_sha256=rows_sha256, train=train, held=held,
        untrained=untrained, rule=rule_scores(examples, train, held, index["word_pieces"]),
        fitting=ff.fitting_record(heads, wall, processor, codecarbon, reason), colab=colab_run(folder),
    )
    rm.write_json(out / "comparison.json", comparison)
    plot_layers(comparison, out / "exact_match_by_layer.png")
    summary = {
        "head only, the layer the cross-check chose": {
            key: value for key, value in comparison["head only, the layer the cross-check chose"].items()
            if key != "validation scores"
        },
        "untrained letter design, exact match": (comparison["untrained letter design"] or {}).get("all", {}).get("exact match"),
        "most-common-move rule, exact match": comparison["most-common-move rule"]["all"]["exact match"],
        "warnings": comparison["warnings"],
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
