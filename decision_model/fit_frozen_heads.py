"""Fit batch 4's frozen-model heads on the laptop from a run's saved numbers, and score them.

From the repository root, with the run's folder copied from Google Drive:

    uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib --with torch \\
        --with codecarbon==3.3.3 python -I decision_model/fit_frozen_heads.py \\
        --run <the run's folder> --rows-a runs/batch2/rows_2025_condA.jsonl \\
        --rows-b runs/batch2/rows_2025_condB.jsonl --out <folder>

For every model, condition and layer the run recorded, it fits one head with
own_build.train_frozen_layer on the training plays: 3 weights per hidden number and 3 offsets. A
5-fold cross-check within the training games, dealt by seed 3407, picks each head's shrinkage
strength, and the head with the lowest cross-check loss gives each model and condition its best
layer. Only then is every head scored on the held-out plays of 2025 with scorer.py; those scores
choose nothing. No language model runs, and no 2026 play is read.

    ... python -I decision_model/fit_frozen_heads.py --features-pt <batch 3's untrained/features.pt> \\
        --rows-b runs/batch2/rows_2025_condB.jsonl --out <folder>

fits batch 3's one-layer numbers (the 4B model's last layer on Condition B) the same way, to check
that the laptop's fitting reproduces batch 3's frozen model. A run's own head for that layer gets
the same check, which checks the recording too. If a fit on batch 3's 651 held-out plays misses
0.177 by more than 0.005, the command says to stop and ask, and exits with status 1.

    ... python -I decision_model/fit_frozen_heads.py --run <the full run's folder> \\
        --heldout-run <the held-out-alone run's folder> --rows-a ... --rows-b ... --out <folder>

fits each head on the full run's training numbers, read in groups of 8, and scores it on the
held-out-alone run's numbers, each play read alone, as batch 3 read its held-out plays. Before any
fitting, mixed_sources checks that the two runs hold the same heads, the same model revisions and
rows files, the same held-out plays with the same splits, and the same word pieces per play; any
mismatch stops the command. The cross-check sees only training numbers, so it picks the same
strengths and layers as a fit on the full run alone. The cost plot then takes the held-out-alone
run's cost per decision, read one at a time over every held-out play.

It writes comparison.json, each head's held-out predictions in heads/, points_by_layer.png and,
for a run, cost_against_quality.png. CodeCarbon, if installed, estimates the fitting's energy into
codecarbon_fitting.csv; without it the comparison says so.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from decision_model import layer_record as lr  # noqa: E402
from decision_model import own_build as ob  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from decision_model import run_report as rr  # noqa: E402
from decision_model import scorer as sc  # noqa: E402

SEED = 3407  # deals the training games into the cross-check's folds
BATCH3_LAYER = ("4B", "B", 32)  # batch 3's features.pt: the 4B model's last layer, Condition B
BATCH3_POINTS = 0.177  # batch 3's frozen model on the 651 held-out plays
BATCH3_HELD_OUT_PLAYS = 651
REPRODUCTION_TOLERANCE = 0.005  # the plan, sections 4 and 8: a bigger miss stops the batch
# Condition B's rows file that batch 3 read (runs/batch2/rows_2025_condB.jsonl). Its features.pt
# has no recorded fingerprint, so the comparison records the one the laptop reads.
BATCH3_ROWS_SHA256 = "f1d0af31cc5df86cbd3214f43de508f5d41940718c8bb4b9690a88323509c95b"
MODEL_COLOURS = {"0.8B": "#4C72B0", "4B": "#55A868", "9B": "#C44E52"}
CONDITION_STYLES = {"A": "o", "B": "s"}


# ---------------------------------------------------------------------------- the saved numbers


def head_name(model, condition, layer):
    return f"{lr.model_folder(model)}_cond{condition}_layer{layer:02d}"


def run_sources(run_dir):
    """Every head a run's folder holds: (model, condition, layer, a loader for its numbers, the
    play keys, their splits and word pieces, the condition folder). The loader checks the file's
    SHA-256 and shape before it returns the float32 array."""
    import numpy as np

    run_dir = Path(run_dir)
    sources = []
    for model in lr.MODEL_ORDER:
        for condition in lr.CONDITIONS:
            folder = run_dir / lr.model_folder(model) / f"cond{condition}"
            if not (folder / "index.json").is_file():
                continue
            index = lr.read_json(folder / "index.json")
            if (index["model"], index["condition"]) != (model, condition):
                raise ValueError(f"{folder}: index.json names {index['model']}, Condition {index['condition']}")
            for layer in index["layers"]:
                record = index["files"][str(layer)]

                def load(path=folder / record["file"], record=record):
                    found = rm.sha256_file(path)
                    if found != record["sha256"]:
                        raise ValueError(f"{path}: SHA-256 {found}, index.json says {record['sha256']}")
                    array = np.load(path, allow_pickle=False)
                    if list(array.shape) != record["shape"] or array.dtype != np.float32:
                        raise ValueError(f"{path}: {array.dtype} {list(array.shape)}, index.json says {record['shape']}")
                    return array

                sources.append({
                    "model": model, "condition": condition, "layer": layer, "load": load,
                    "keys": index["play_keys"], "splits": index["splits"], "word_pieces": index["word_pieces"],
                    "rows_sha256": index.get("rows_sha256"), "folder": folder,
                    "revision": index.get("revision"), "layer meaning": index.get("layer meaning"),
                    "held-out numbers from": None,  # None: the run's own
                })
    if not sources:
        raise ValueError(f"{run_dir} holds no recorded numbers (no <model>/cond<A|B>/index.json)")
    return sources


def _first(items, count=3):
    return ", ".join(str(item) for item in list(items)[:count])


def check_heldout_plays(label, train, held):
    """The held-out-alone run's plays against the full run's, for one head: the same model
    revision, rows file and layer meaning, each recorded in both; each held-out play of the full
    run exactly once, and no other play; the same split and the same word pieces for every play.
    Returns, for each held-out play in the full run's order, its position there and its position
    in the held-out-alone run. Any mismatch raises ValueError."""
    for name in ("revision", "rows_sha256", "layer meaning"):
        for source, which in ((train, "full"), (held, "held-out-alone")):
            if not source[name]:  # an index.json without it cannot be matched
                raise ValueError(f"{label}: {name} is missing from the {which} run's index.json")
        if train[name] != held[name]:
            raise ValueError(f"{label}: {name} {held[name]!r} in the held-out-alone run, {train[name]!r} in the full run")
    for keys, which in ((train["keys"], "full"), (held["keys"], "held-out-alone")):
        if len(set(keys)) != len(keys):
            raise ValueError(f"{label}: a play appears twice in the {which} run")
    train_split = dict(zip(train["keys"], train["splits"], strict=True))
    held_split = dict(zip(held["keys"], held["splits"], strict=True))
    unknown = [key for key in held["keys"] if key not in train_split]
    if unknown:
        raise ValueError(f"{label}: {len(unknown)} plays of the held-out-alone run are not in the full run: {_first(unknown)}")
    other = [key for key in held["keys"] if held_split[key] != train_split[key]]
    if other:
        raise ValueError(f"{label}: {len(other)} plays have another split in the held-out-alone run than in the full "
                         f"run: {_first(f'{key} ({held_split[key]} against {train_split[key]})' for key in other)}")
    training = [key for key in held["keys"] if held_split[key] != "heldout"]
    if training:
        raise ValueError(f"{label}: the held-out-alone run holds {len(training)} training plays: {_first(training)}")
    missing = [key for key in train["keys"] if train_split[key] == "heldout" and key not in held_split]
    if missing:
        raise ValueError(f"{label}: {len(missing)} held-out plays of the full run are missing from the held-out-alone "
                         f"run: {_first(missing)}")
    pieces = dict(zip(train["keys"], train["word_pieces"], strict=True))
    changed = [key for key, count in zip(held["keys"], held["word_pieces"], strict=True) if count != pieces[key]]
    if changed:
        raise ValueError(f"{label}: {len(changed)} plays have another count of word pieces in the two runs: {_first(changed)}")
    where = {key: i for i, key in enumerate(held["keys"])}
    positions = [i for i, key in enumerate(train["keys"]) if train_split[key] == "heldout"]
    return positions, [where[train["keys"][i]] for i in positions]


def mixed_sources(train_run, heldout_run):
    """Every head of train_run, with its held-out plays' numbers taken from heldout_run.

    train_run is the full run, which read every play in groups of 8; heldout_run is the
    held-out-alone run, which read each held-out play alone, as batch 3 did. Both must hold the
    same models, conditions and layers, and check_heldout_plays must pass for each; all of this is
    checked before any fitting. The loader checks both files' SHA-256 and shape, and that both hold
    as many hidden numbers per play."""
    train_sources = run_sources(train_run)
    held_sources = {(s["model"], s["condition"], s["layer"]): s for s in run_sources(heldout_run)}
    heads = [(s["model"], s["condition"], s["layer"]) for s in train_sources]
    if set(heads) != set(held_sources):
        raise ValueError(f"the two runs hold different heads: only in the full run {sorted(set(heads) - set(held_sources))}, "
                         f"only in the held-out-alone run {sorted(set(held_sources) - set(heads))}")
    name = Path(heldout_run).name
    sources = []
    for head, train in zip(heads, train_sources, strict=True):
        held, label = held_sources[head], head_name(*head)
        positions, order = check_heldout_plays(label, train, held)

        def load(train=train, held=held, positions=positions, order=order, label=label):
            features, alone = train["load"](), held["load"]()
            if alone.shape[1] != features.shape[1]:
                raise ValueError(f"{label}: {alone.shape[1]} hidden numbers per play in the held-out-alone run, "
                                 f"{features.shape[1]} in the full run")
            features[positions] = alone[order]
            return features

        sources.append({**train, "load": load, "held-out numbers from": name})
    return sources


def batch3_source(path):
    """Batch 3's features.pt as one head's source: its training plays, then its scored plays."""
    import torch

    saved = torch.load(path, weights_only=True)
    keys = list(saved["train_keys"]) + list(saved["score_keys"])
    features = torch.cat([saved["train"], saved["score"]]).float().numpy()
    model, condition, layer = BATCH3_LAYER
    return {
        "model": model, "condition": condition, "layer": layer, "load": lambda: features, "keys": keys,
        "splits": None, "word_pieces": None, "rows_sha256": None, "folder": None,
    }


# ---------------------------------------------------------------------------- one head


def check_plays(keys, splits, rows):
    """Each play's row and split, checked: every key is a play of the rows file, no play is from
    2026, no play repeats, and the recorded splits match the rows file's."""
    by_key = {row["play_key"]: row for row in rows}
    if len(set(keys)) != len(keys):
        raise ValueError("a play appears twice among the recorded numbers")
    for i, key in enumerate(keys):
        if str(key).startswith("2026") or key not in by_key or str(by_key[key]["game_id"]).startswith("2026"):
            raise ValueError(f"{key}: not a 2025 play of the rows file")
        if splits is not None and splits[i] != by_key[key]["split"]:
            raise ValueError(f"{key}: recorded as {splits[i]}, the rows file says {by_key[key]['split']}")
    return [by_key[key] for key in keys]


def fit_head(features, keys, splits, rows, word_pieces=None, *, seed=SEED, strengths=ob.HEAD_STRENGTHS,
             folds=ob.HEAD_FOLDS, iterations=ob.HEAD_ITERATIONS):
    """Fit one head on the training plays and score its held-out plays.

    Returns the fitted layer, the held-out predictions in the scorer's format, and the fit's wall
    time and processor time. Only the training plays' numbers reach the fitting."""
    import torch

    chosen = check_plays(keys, splits, rows)
    examples = [ob.examples([row], row["split"])[0] for row in chosen]
    train = [i for i, row in enumerate(chosen) if row["split"] == "train"]
    held = [i for i, row in enumerate(chosen) if row["split"] == "heldout"]
    if not train or not held:
        raise ValueError(f"{len(train)} training plays and {len(held)} held-out plays: need both")
    x = torch.as_tensor(features, dtype=torch.float32)
    wall, processor = time.perf_counter(), time.process_time()
    layer = ob.train_frozen_layer(
        x[train], [ob.action_allowed(examples[i]) for i in train], [ob.action_gold(examples[i]) for i in train],
        [examples[i]["game_id"] for i in train], seed, strengths=strengths, folds=folds, iterations=iterations,
    )
    times = {"wall seconds, fitting": time.perf_counter() - wall, "processor seconds, fitting": time.process_time() - processor}
    began = time.perf_counter()
    scores = ob.layer_scores(layer, x[held])
    seconds = (time.perf_counter() - began) / len(held)
    predictions = [
        ob.prediction(examples[i], ob.by_letter(examples[i], s), seconds, 0 if word_pieces is None else word_pieces[i])
        for i, s in zip(held, scores)
    ]
    times["wall seconds, scoring the held-out plays"] = seconds * len(held)
    counts = {"training plays": len(train), "held-out plays": len(held), "hidden numbers": int(x.shape[1])}
    return layer, predictions, times | counts


def cross_check_loss(layer):
    return layer["cross-check loss by strength"][f"{layer['strength']:g}"]


# ---------------------------------------------------------------------------- all heads


def fit_all(sources, rows_by_condition, table, out_dir, *, seed=SEED, strengths=ob.HEAD_STRENGTHS,
            folds=ob.HEAD_FOLDS, iterations=ob.HEAD_ITERATIONS, log=print):
    """Fit and score every head; write each head's predictions and layer into out_dir/heads."""
    plays = sc.play_records(table)
    heads_dir = Path(out_dir) / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)
    heads = []
    for source in sources:
        condition = source["condition"]
        rows = rows_by_condition[condition]
        features = source["load"]()
        layer, predictions, facts = fit_head(
            features, source["keys"], source["splits"], rows, source["word_pieces"],
            seed=seed, strengths=strengths, folds=folds, iterations=iterations,
        )
        del features
        name = head_name(source["model"], condition, source["layer"])
        rm.write_jsonl(heads_dir / f"{name}_predictions.jsonl", predictions)
        rm.write_json(heads_dir / f"{name}_head.json", ob.layer_record(layer))
        results = sc.score(table, rows, predictions)
        _, per_play, _ = sc.score_model(rr.held_out_predictions(rows, predictions, plays), plays, "probs")
        model_way = results["ways of choosing"][sc.MODEL_RAW]
        heads.append({
            "head": name,
            "model": source["model"],
            "condition": condition,
            "layer": source["layer"],
            "strength": layer["strength"],
            "strength at an end of the range": layer["strength at an end of the range"],
            "cross-check loss": cross_check_loss(layer),
            "cross-check loss by strength": layer["cross-check loss by strength"],
            "held-out plays": model_way["plays"],
            "held-out numbers from": source.get("held-out numbers from"),
            "points given up": model_way["points given up"],
            "best action chosen": model_way["best action chosen"],
            "by kind": model_way["by kind"],
            "predictions SHA-256": rm.sha256_file(heads_dir / f"{name}_predictions.jsonl"),
            **facts,
            "_per_play": per_play,
            "_others": {key: results["ways of choosing"][key] for key in (sc.RULES, sc.COACHES, sc.ALWAYS_TRY)},
        })
        log(f"{name}: strength {layer['strength']:g}, cross-check loss {cross_check_loss(layer):.4f}, "
            f"{model_way['points given up']:.4f} points per play, {facts['wall seconds, fitting']:.1f} s")
    return heads


def best_layers(heads):
    """Each model and condition's head with the lowest cross-check loss: the training games choose."""
    best = {}
    for head in heads:
        key = (head["model"], head["condition"])
        if key not in best or head["cross-check loss"] < best[key]["cross-check loss"]:
            best[key] = head
    return best


def untrained_scores(run_dir, rows_by_condition, table):
    """The untrained letter design's points given up, per model and condition, from the run."""
    out = {}
    for model in lr.MODEL_ORDER:
        for condition in lr.CONDITIONS:
            path = Path(run_dir) / lr.model_folder(model) / f"cond{condition}" / "predictions_untrained.jsonl"
            if path.is_file():
                results = sc.score(table, rows_by_condition[condition], sc.read_predictions(path))
                out[f"{model}, Condition {condition}"] = results["ways of choosing"][sc.MODEL_RAW]["points given up"]
    return out


def run_costs(run_dir):
    """Each model and condition's seconds, card energy and USD per decision, from the run."""
    out = {}
    for model in lr.MODEL_ORDER:
        path = Path(run_dir) / lr.model_folder(model) / "metrics.json"
        if path.is_file():
            metrics = lr.read_json(path)
            for condition, block in metrics.get("by condition", {}).items():
                out[f"{model}, Condition {condition}"] = block[lr.PER_DECISION]
    return out


def run_reading(run_dir):
    """How a run's recording read its plays, from its metrics: "batches of 8" or "one at a time";
    None when the metrics do not say, or when its models or conditions disagree."""
    labels = set()
    for model in lr.MODEL_ORDER:
        path = Path(run_dir) / lr.model_folder(model) / "metrics.json"
        if path.is_file():
            for block in lr.read_json(path).get("by condition", {}).values():
                labels |= {key.removeprefix("recording, ") for key in block
                           if key.startswith("recording, ") and key != "recording, cost and co2"}
    return labels.pop() if len(labels) == 1 else None


def compare(heads, table, *, rows_sha256, fitting, untrained=None, costs=None, reproduction=None):
    """comparison.json's content."""
    plays = sc.play_records(table)
    best = best_layers(heads)
    first = heads[0]["_others"]
    out = {
        "rows files SHA-256": rows_sha256,
        "seed for the folds": SEED,
        "strengths": list(ob.HEAD_STRENGTHS),
        "folds": ob.HEAD_FOLDS,
        "iterations": ob.HEAD_ITERATIONS,
        "how the best layer is chosen": "the lowest cross-check loss within the training games; the held-out plays only score",
        "heads": [{k: v for k, v in head.items() if not k.startswith("_")} for head in heads],
        "best layer by the cross-check": {
            f"{model}, Condition {condition}": {
                "layer": head["layer"], "strength": head["strength"], "cross-check loss": head["cross-check loss"],
                "points given up": head["points given up"], "best action chosen": head["best action chosen"],
            }
            for (model, condition), head in sorted(best.items())
        },
        "other ways of choosing": first,
        "untrained letter design, points given up": untrained or {},
        "fitting": fitting,
    }
    gaps = {}
    for model in lr.MODEL_ORDER:
        if (model, "A") in best and (model, "B") in best:
            gaps[model] = rr.paired_difference(best[(model, "A")]["_per_play"], best[(model, "B")]["_per_play"], plays)
    out["Condition A minus Condition B, best layers"] = gaps
    if costs:
        out["cost against quality"] = {
            label: {"points given up, best layer": out["best layer by the cross-check"][label]["points given up"], **block}
            for label, block in costs.items() if label in out["best layer by the cross-check"]
        }
    if reproduction is not None:
        out["batch 3 reproduction"] = reproduction
    return out


# ---------------------------------------------------------------------------- plots


def plot_layers(comparison, path):
    """Points given up by layer, one line per model and condition, with the heuristic rules and the
    coaches as dashed lines; the chosen best layer is ringed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    lines = {}
    for head in comparison["heads"]:
        lines.setdefault((head["model"], head["condition"]), []).append((head["layer"], head["points given up"]))
    best = comparison["best layer by the cross-check"]
    for (model, condition), points in sorted(lines.items(), key=lambda item: (lr.MODEL_ORDER.index(item[0][0]), item[0][1])):
        points.sort()
        colour = MODEL_COLOURS.get(model, "black")
        ax.plot([p[0] for p in points], [p[1] for p in points], color=colour, marker=CONDITION_STYLES.get(condition, "o"),
                linestyle="-" if condition == "B" else ":", linewidth=1.4, markersize=4,
                label=f"Qwen3.5-{model}, Condition {condition}")
        chosen = best[f"{model}, Condition {condition}"]
        ax.scatter([chosen["layer"]], [chosen["points given up"]], s=110, facecolors="none", edgecolors=colour, zorder=4)
    others = comparison["other ways of choosing"]
    for name, label, colour in ((sc.RULES, "heuristic rules", "#8C8C8C"), (sc.COACHES, "coaches", "#8172B2")):
        level = others[name]["points given up"]
        ax.axhline(level, color=colour, linestyle="--", linewidth=1)
        ax.annotate(label, (0.01, level), xycoords=("axes fraction", "data"), xytext=(0, 2),
                    textcoords="offset points", va="bottom", ha="left", fontsize=8, color=colour)
    ax.set_xlabel("Layer whose numbers the head reads")
    ax.set_ylabel("Points given up per play, held-out plays")
    ax.set_ylim(bottom=0)
    plays = comparison["heads"][0]["held-out plays"]
    reading = comparison.get("held-out plays read")
    read = "" if reading is None else f", read {reading}" if reading == lr.ONE_AT_A_TIME else f", read in {reading}"
    ax.set_title(f"Frozen model with a one-layer head, by layer, on the {plays} held-out plays{read}\n"
                 "(ringed: the layer the cross-check within the training games chose)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))  # outside, clear of the lines
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cost(comparison, path):
    """Each model and condition's best-layer points given up against its card energy and its
    seconds per decision, read one at a time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    panels = (("card_j", "Card energy per decision, joules"), ("seconds", "Seconds per decision"))
    for ax, (field, label) in zip(axes, panels):
        for name, entry in comparison.get("cost against quality", {}).items():
            figures = entry.get("one at a time") or {}
            if figures.get(field) is None:
                continue
            model, condition = name.split(", Condition ")
            ax.scatter([figures[field]], [entry["points given up, best layer"]], s=40,
                       color=MODEL_COLOURS.get(model, "black"), marker=CONDITION_STYLES.get(condition, "o"))
            ax.annotate(f"{model} {condition}", (figures[field], entry["points given up, best layer"]),
                        xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set_xlabel(f"{label}, one at a time")
        ax.set_ylabel("Points given up per play, best layer")
        ax.margins(x=0.2, y=0.15)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    fig.suptitle("Cost against quality: each model and condition at its cross-checked best layer", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- energy of the fitting


def start_codecarbon(out_dir, project_name="decision_model_batch4_fitting"):
    """CodeCarbon's offline tracker for this process, or (None, the reason). Batch 5's fitter passes
    its own project name."""
    try:
        from codecarbon import OfflineEmissionsTracker

        tracker = OfflineEmissionsTracker(
            country_iso_code="USA", tracking_mode="process", measure_power_secs=1,
            project_name=project_name, output_dir=str(out_dir),
            output_file="codecarbon_fitting.csv", log_level="error",
        )
        tracker.start()
        return tracker, None
    except Exception as error:
        return None, f"CodeCarbon did not start: {error!r}"


def stop_codecarbon(tracker):
    import dataclasses

    try:
        tracker.stop()
        data = tracker.final_emissions_data
        data = dataclasses.asdict(data) if dataclasses.is_dataclass(data) else dict(vars(data))
        return rm.codecarbon_summary(data), None
    except Exception as error:
        return None, f"CodeCarbon did not stop cleanly: {error!r}"


def fitting_record(heads, wall, processor, codecarbon, reason):
    return {
        "heads": len(heads),
        "wall seconds, all heads": wall,
        "processor seconds, all heads": processor,
        "wall seconds per head, mean": statistics.fmean(h["wall seconds, fitting"] for h in heads) if heads else None,
        "processor seconds per head, mean": statistics.fmean(h["processor seconds, fitting"] for h in heads) if heads else None,
        "where": "the laptop's processor; no language model runs",
        "codecarbon, this process": codecarbon,
        "codecarbon, not recorded": reason,
    }


# ---------------------------------------------------------------------------- the command


def reproduction_record(heads):
    """Batch 3's frozen model against the laptop's fit of the layer batch 3 read (the 4B model's
    last layer on Condition B), from batch 3's features.pt or from a batch 4 run; None if no head
    reads that layer. Only a fit scored on batch 3's 651 held-out plays can be compared, so a
    trial's record says it is not comparable."""
    found = [head for head in heads if (head["model"], head["condition"], head["layer"]) == BATCH3_LAYER]
    if not found:
        return None
    head = found[0]
    gap = head["points given up"] - BATCH3_POINTS
    comparable = head["held-out plays"] == BATCH3_HELD_OUT_PLAYS
    return {
        "head": head["head"],
        "batch 3's points given up": BATCH3_POINTS,
        "laptop's points given up": head["points given up"],
        "difference": gap,
        "tolerance": REPRODUCTION_TOLERANCE,
        "held-out plays": head["held-out plays"],
        "held-out numbers from": head.get("held-out numbers from"),
        "comparable: batch 3's 651 held-out plays": comparable,
        "within the tolerance": abs(gap) <= REPRODUCTION_TOLERANCE,
        "the plan says stop and ask": comparable and abs(gap) > REPRODUCTION_TOLERANCE,
        "strength picked": head["strength"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="a batch 4 run's folder, copied from Google Drive")
    source.add_argument("--features-pt", help="batch 3's untrained/features.pt")
    ap.add_argument("--heldout-run", help="the held-out-alone run's folder: its held-out numbers, each play read alone, "
                                          "replace the --run's (needs --run)")
    ap.add_argument("--rows-a", help="Condition A's rows file")
    ap.add_argument("--rows-b", required=True, help="Condition B's rows file")
    ap.add_argument("--out", required=True, help="folder for the comparison, the heads and the plots")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding the three input files")
    args = ap.parse_args(argv)
    if args.heldout_run and not args.run:
        ap.error("--heldout-run needs --run: the training plays' numbers come from the full run")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_by_condition = {"B": dr.read_rows(args.rows_b)}
    rows_sha256 = {"B": sc.sha256_of(args.rows_b)}
    if args.rows_a:
        rows_by_condition["A"] = dr.read_rows(args.rows_a)
        rows_sha256["A"] = sc.sha256_of(args.rows_a)
    if args.run:
        sources = mixed_sources(args.run, args.heldout_run) if args.heldout_run else run_sources(args.run)
        for item in sources:
            if item["condition"] not in rows_by_condition:
                ap.error(f"the run holds Condition {item['condition']}; pass --rows-{item['condition'].lower()}")
            if item["rows_sha256"] != rows_sha256[item["condition"]]:
                ap.error(f"Condition {item['condition']}'s rows file is not the one the run read")
    else:
        if rows_sha256["B"] != BATCH3_ROWS_SHA256:
            ap.error("--rows-b is not the Condition B rows file batch 3 read")
        sources = [batch3_source(args.features_pt)]
    published, components, pbp, _ = dr.load_inputs(args.data)
    table, _ = dr.play_table(published, components, pbp)

    # Scored before the fits, so that an incomplete predictions file stops the script at once.
    untrained = untrained_scores(args.run, rows_by_condition, table) if args.run else None
    untrained_alone = untrained_scores(args.heldout_run, rows_by_condition, table) if args.heldout_run else None
    tracker, reason = start_codecarbon(out)
    wall, processor = time.perf_counter(), time.process_time()
    heads = fit_all(sources, rows_by_condition, table, out)
    wall, processor = time.perf_counter() - wall, time.process_time() - processor
    codecarbon = None
    if tracker is not None:
        codecarbon, reason = stop_codecarbon(tracker)
    reproduction = reproduction_record(heads)
    if reproduction is not None and args.features_pt:
        reproduction["features file SHA-256"] = sc.sha256_of(args.features_pt)
    held_run = args.heldout_run or args.run  # the run whose held-out numbers the heads score on
    comparison = compare(
        heads, table, rows_sha256=rows_sha256, fitting=fitting_record(heads, wall, processor, codecarbon, reason),
        untrained=untrained,
        costs=run_costs(held_run) if held_run else None,
        reproduction=reproduction,
    )
    comparison["held-out numbers from"] = Path(held_run).name if held_run else "batch 3's features.pt"
    comparison["held-out plays read"] = run_reading(held_run) if held_run else lr.ONE_AT_A_TIME
    if args.heldout_run:
        comparison["training numbers from"] = Path(args.run).name
        comparison["cost per decision from"] = Path(args.heldout_run).name
        comparison["untrained letter design, points given up, held-out-alone run"] = untrained_alone
    rm.write_json(out / "comparison.json", comparison)
    plot_layers(comparison, out / "points_by_layer.png")
    if comparison.get("cost against quality"):
        plot_cost(comparison, out / "cost_against_quality.png")
    print(json.dumps({k: comparison[k] for k in ("best layer by the cross-check", "fitting")}, indent=1))
    if "batch 3 reproduction" in comparison:
        print(json.dumps(comparison["batch 3 reproduction"], indent=1))
        if comparison["batch 3 reproduction"]["the plan says stop and ask"]:
            print(f"STOP: the 4B model's last layer on Condition B misses batch 3's {BATCH3_POINTS} by more than "
                  f"{REPRODUCTION_TOLERANCE}; the plan says stop and ask Joseph.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
