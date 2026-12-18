"""Why 77 training plays got other numbers in batch 4 than in batch 3: how each batch grouped them.

Both batches read their training plays 8 at a time, one forward pass per group. Each group is
padded at the end to its longest prompt; this script calls that length the group's padded width.
Batch 3 grouped only the 2,704 training plays, in file order (build_notebook_batch3.py:
own_build.read_batched over the training plays). Batch 4's full run grouped all 3,355 plays in
file order, held-out plays included (layer_record.record_plays over
layer_record.chosen_rows(rows, "full")). So most training plays got new group-mates, and some
groups changed shape.

The script rebuilds both batches' groups by that rule and checks batch 4's against the calls its
run logged. Batch 3 logged no calls, so its order is checked against the rows file instead. Batch 3
recorded no word pieces either, so both batches' widths use batch 4's counts; the metrics.json
beside batch 3's features.pt must name the model revision batch 4 read. Then
it compares the two batches' numbers for the 4B model's last layer in Condition B, the one layer
batch 3 recorded, play by play and bit for bit. It checks one rule: a training play's numbers
differ exactly when its group's count of plays changed, or when its padded width moved across a cut
(at most the cut against more). More than one rule can fit, so it also tries every cut over the
widths seen, and widths rounded up to blocks of 1 to 128 word pieces.

With --trial-run, it repeats the comparison inside batch 4 for every model, condition and layer:
the trial read 100 of the same plays in other groups. With --full-check, it prints the effect on
the head, from batch4_full_check.py's results: the points given up by the head trained on each
batch's numbers.

From the repository root:

    uvx --offline --with pandas --with numpy --with pyarrow --with torch python -I decision_model/batch4_regroup_check.py \\
        --run <batch 4's full run folder> --batch3-features <batch 3's untrained/features.pt> \\
        --rows-b runs/batch2/rows_2025_condB.jsonl --trial-run <batch 4's trial folder> \\
        --full-check records/batch4_report_decision_models_12-15-2026-rev01_results.json --out <folder>

It runs no model. It writes regroup_check.json and prints its tables. It exits with status 1 when
the rule at --cut sorts any training play wrongly.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from decision_model import fit_frozen_heads as ff  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import scorer as sc  # noqa: E402

CUT = 160  # word pieces: the only cut that sorts batch 3's and batch 4's training plays without error
BLOCKS = (1, 2, 4, 8, 16, 32, 64, 128)  # widths rounded up to a multiple of each
# The five ways a training play's group can change, in the order the report's table lists them.
SAME_WIDTH = "same number of plays, same padded width"
SAME_SIDE = "same number of plays, padded width changed but stayed on one side of the cut"
ROSE = "same number of plays, padded width rose across the cut"
FELL = "same number of plays, padded width fell across the cut"
COUNT_CHANGED = "number of plays in the group changed"
CASES = (SAME_WIDTH, SAME_SIDE, ROSE, FELL, COUNT_CHANGED)


# ---------------------------------------------------------------------------- the groups


def groups(keys, size=lr.BATCH_SIZE):
    """The plays of each forward pass, sliced as record_plays and read_batched slice them: in the
    order given, size at a time; the last group holds what is left."""
    keys = list(keys)
    return [keys[start:start + size] for start in range(0, len(keys), size)]


def shapes(grouped, word_pieces):
    """{play_key: (group number, plays in the group, padded width)}. The padded width is the
    group's longest prompt, in word pieces."""
    out = {}
    for number, group in enumerate(grouped):
        width = max(word_pieces[key] for key in group)
        for key in group:
            out[key] = (number, len(group), width)
    return out


def check_logged(rebuilt, calls, condition, word_pieces):
    """Stop unless the run's logged recording calls for the condition hold the rebuilt groups, in
    order, with the same word pieces per play."""
    logged = sorted((c for c in calls if c["condition"] == condition and c["phase"] == "recording"),
                    key=lambda c: c["call"])
    found = [list(c["play_keys"]) for c in logged]
    if found != rebuilt:
        first = next((i for i, (a, b) in enumerate(zip(found, rebuilt)) if a != b), min(len(found), len(rebuilt)))
        raise ValueError(f"Condition {condition}: the logged calls hold other groups than the rule gives, "
                         f"from group {first + 1} ({len(found)} logged, {len(rebuilt)} rebuilt)")
    for call in logged:
        if list(call["word_pieces"]) != [word_pieces[key] for key in call["play_keys"]]:
            raise ValueError(f"Condition {condition}, call {call['call']}: its word pieces differ from index.json's")


# ---------------------------------------------------------------------------- the numbers


def differences(first, second):
    """Row by row, for two plays x numbers float32 arrays: (identical bit for bit, the largest
    absolute difference, the relative size, the share of numbers that changed). The relative size
    is the length of the difference over the length of first's row; length is the square root of
    the sum of squares."""
    import numpy as np

    first, second = np.asarray(first, dtype=np.float32), np.asarray(second, dtype=np.float32)
    if first.shape != second.shape:
        raise ValueError(f"shapes {first.shape} and {second.shape} differ")
    identical = np.all(first.view(np.uint32) == second.view(np.uint32), axis=1)
    a, b = first.astype(np.float64), second.astype(np.float64)
    gap = np.abs(a - b)
    length = np.linalg.norm(a, axis=1)
    relative = np.divide(np.linalg.norm(a - b, axis=1), length, out=np.full(len(a), np.nan), where=length > 0)
    return identical, gap.max(axis=1, initial=0.0), relative, (gap > 0).mean(axis=1)


def spread(values):
    """Largest, median and smallest of the finite values, or None when there are none. A relative
    size is not finite (NaN, or None in a play's entry) for a row of zeros; such values are counted
    apart, not ranked."""
    values = [float("nan") if v is None else float(v) for v in values]
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return None
    out = {"largest": max(finite), "median": statistics.median(finite), "smallest": min(finite)}
    if len(finite) < len(values):
        out["values left out, not finite"] = len(values) - len(finite)
    return out


# ---------------------------------------------------------------------------- the rule


def case_of(before, after, cut=CUT):
    """Which of CASES a play's change of group falls in; before and after are shapes' tuples."""
    (_, plays_before, width_before), (_, plays_after, width_after) = before, after
    if plays_before != plays_after:
        return COUNT_CHANGED
    if width_before == width_after:
        return SAME_WIDTH
    if (width_before <= cut) == (width_after <= cut):
        return SAME_SIDE
    return ROSE if width_before <= cut else FELL


def predicted_to_differ(before, after, cut=CUT):
    """The rule: the group's count of plays changed, or its padded width moved across the cut."""
    return case_of(before, after, cut) in (ROSE, FELL, COUNT_CHANGED)


def rounded_rule(before, after, block):
    """The other rule: the count changed, or the width rounded up to a multiple of block changed."""
    (_, plays_before, width_before), (_, plays_after, width_after) = before, after
    return plays_before != plays_after or -(-width_before // block) != -(-width_after // block)


def rule_check(before, after, differ, cut=CUT, blocks=BLOCKS):
    """The rule at the cut against what was found, play by play, for the plays in differ
    ({play_key: True when its numbers differ}). Returns each case's plays, identical and differing;
    the four counts of predicted against found; the errors at every cut over the widths seen; and
    the errors of each rounding block."""
    keys = list(differ)
    table = {case: {"plays": 0, "identical": 0, "differ": 0} for case in CASES}
    for key in keys:
        entry = table[case_of(before[key], after[key], cut)]
        entry["plays"] += 1
        entry["differ" if differ[key] else "identical"] += 1
    found = {"predicted equal, equal": 0, "predicted equal, differ": 0,
             "predicted to differ, equal": 0, "predicted to differ, differ": 0}
    for key in keys:
        predicted = "predicted to differ" if predicted_to_differ(before[key], after[key], cut) else "predicted equal"
        found[f"{predicted}, {'differ' if differ[key] else 'equal'}"] += 1
    widths = sorted({shape[2] for key in keys for shape in (before[key], after[key])})
    by_cut = {str(c): sum(predicted_to_differ(before[k], after[k], c) != differ[k] for k in keys)
              for c in range(widths[0] - 1, widths[-1] + 1)} if widths else {}
    by_block = {str(b): sum(rounded_rule(before[k], after[k], b) != differ[k] for k in keys) for b in blocks}
    return {
        "cut, word pieces": cut,
        "by case": table,
        "predicted against found": found,
        "errors": found["predicted equal, differ"] + found["predicted to differ, equal"],
        "errors by cut": by_cut,
        "cuts with no error": [int(c) for c, errors in by_cut.items() if errors == 0],
        "errors by rounding block": by_block,
        "rounding blocks with no error": [int(b) for b, errors in by_block.items() if errors == 0],
    }


# ---------------------------------------------------------------------------- batch 3 against batch 4


def regroup(train_keys, train_numbers, keys, numbers, splits, word_pieces, *, size=lr.BATCH_SIZE, cut=CUT,
            score_keys=(), score_numbers=None):
    """Batch 3 against batch 4, for one layer.

    train_keys and train_numbers are batch 3's training plays, in the order it read them;
    score_keys and score_numbers its held-out plays, each read alone. keys, numbers, splits and
    word_pieces are batch 4's, every play in the order its full run read them. Batch 3 recorded no
    word pieces; it read the same rows file with the same tokenizer, so batch 4's serve for both."""
    position = {key: i for i, key in enumerate(keys)}
    pieces = dict(zip(keys, word_pieces, strict=True))
    split = dict(zip(keys, splits, strict=True))
    if [key for key in keys if split[key] == "train"] != list(train_keys):
        raise ValueError("batch 3's training plays are not batch 4's training plays in batch 4's order")
    grouped = {"batch 3": groups(train_keys, size), "batch 4": groups(keys, size)}
    before, after = shapes(grouped["batch 3"], pieces), shapes(grouped["batch 4"], pieces)
    identical, largest, relative, changed = differences(train_numbers, numbers[[position[k] for k in train_keys]])
    differ = {key: not same for key, same in zip(train_keys, identical.tolist())}
    rule = rule_check(before, after, differ, cut)
    differing = [
        {"play": key, "own word pieces": pieces[key],
         "batch 3 group: plays, padded width": [before[key][1], before[key][2]],
         "batch 4 group: plays, padded width": [after[key][1], after[key][2]],
         "largest difference": float(largest[i]),
         "relative size": float(relative[i]) if math.isfinite(relative[i]) else None,  # None for a row of zeros
         "share of numbers changed": float(changed[i])}
        for i, key in enumerate(train_keys) if differ[key]
    ]
    narrow = {"batch 3": sum(before[k][2] <= cut for k in train_keys), "batch 4": sum(after[k][2] <= cut for k in train_keys)}
    out = {
        "plays per group": size,
        "groups": {name: len(found) for name, found in grouped.items()},
        "plays in the last group": {name: len(found[-1]) if found else 0 for name, found in grouped.items()},
        "padded widths of groups holding training plays": {
            "batch 3": sorted({before[k][2] for k in train_keys}), "batch 4": sorted({after[k][2] for k in train_keys})},
        "training plays in groups at most the cut wide": narrow,
        "training plays": len(train_keys),
        "training plays identical bit for bit": len(train_keys) - len(differing),
        "training plays that differ": len(differing),
        "training plays that kept the same group-mates": sum(
            grouped["batch 3"][before[k][0]] == grouped["batch 4"][after[k][0]] for k in train_keys),
        "groups holding a differing play": {"batch 3": len({before[d["play"]][0] for d in differing}),
                                            "batch 4": len({after[d["play"]][0] for d in differing})},
        "differing plays: largest difference": spread(d["largest difference"] for d in differing),
        "differing plays: relative size": spread(d["relative size"] for d in differing),
        "differing plays: share of numbers changed": spread(d["share of numbers changed"] for d in differing),
        "rule": rule,
        "differing plays": differing,
    }
    if score_numbers is not None and len(score_keys):
        same, gap, size_of, _ = differences(score_numbers, numbers[[position[k] for k in score_keys]])
        out["held-out plays, batch 3 alone against batch 4 in groups"] = {
            "plays": len(score_keys), "identical bit for bit": int(same.sum()),
            "largest difference": spread(gap), "relative size": spread(size_of)}
    return out


# ---------------------------------------------------------------------------- inside batch 4


def run_groups(run_dir, rows):
    """A batch 4 run's groups by the rule, for each condition, checked against its logged calls:
    {model: {condition: shapes}}. The rows give the file order; the run's mode picks its plays.
    Condition B's rows serve both conditions: the two rows files hold the same plays in the same
    order (batch_runs.check_same_plays), and only the state text differs."""
    run_dir = Path(run_dir)
    mode = lr.read_json(run_dir / "batch_metrics.json").get("mode")
    if mode not in lr.RUN_MODES:
        raise ValueError(f"{run_dir.name}: batch_metrics.json names no run mode, so its plays cannot be rebuilt")
    order = [row["play_key"] for row in lr.chosen_rows(rows, mode)]
    out = {}
    for model in lr.MODEL_ORDER:
        folder = run_dir / lr.model_folder(model)
        if not (folder / "calls.jsonl").is_file():
            continue
        calls = [json.loads(line) for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        size = max((c["batch_size"] for c in calls if c["phase"] == "recording"), default=lr.BATCH_SIZE)
        out[model] = {}
        for condition in lr.CONDITIONS:
            index = lr.read_json(folder / f"cond{condition}" / "index.json")
            if index["play_keys"] != order:
                raise ValueError(f"{run_dir.name}, {model}, Condition {condition}: index.json's plays are not those of "
                                 f"the rows file in its order, for a {mode} run (Condition B's rows serve both conditions)")
            pieces = dict(zip(index["play_keys"], index["word_pieces"], strict=True))
            rebuilt = groups(order, size)
            check_logged(rebuilt, calls, condition, pieces)
            out[model][condition] = shapes(rebuilt, pieces)
    return out


def within_batch4(first_run, second_run, rows):
    """The plays two batch 4 runs both read, compared at every model, condition and layer, by how
    their group changed between the runs. For each model and condition: per layer, the count of
    plays in each (case, identical or not); whether every layer gives the same counts; and, for the
    plays whose group kept its count of plays but changed its padded width, each pair of widths
    (first run's to second run's), split by whether the numbers stayed identical. Both runs must
    have read the same rows file and model revision for every head compared."""
    shaped = {name: run_groups(run, rows) for name, run in (("first", first_run), ("second", second_run))}
    sources = {name: {(s["model"], s["condition"], s["layer"]): s for s in ff.run_sources(run)}
               for name, run in (("first", first_run), ("second", second_run))}
    out = {}
    for model in lr.MODEL_ORDER:
        for condition in lr.CONDITIONS:
            if model not in shaped["first"] or model not in shaped["second"]:
                continue
            one, two = shaped["first"][model][condition], shaped["second"][model][condition]
            shared = [key for key in one if key in two]
            layers = sorted(layer for (m, c, layer) in sources["first"] if (m, c) == (model, condition)
                            and (m, c, layer) in sources["second"])
            by_layer, pairs = {}, {}
            for layer in layers:
                a, b = (sources[name][(model, condition, layer)] for name in ("first", "second"))
                for field in ("rows_sha256", "revision"):
                    if a[field] != b[field]:
                        raise ValueError(f"{model}, Condition {condition}, layer {layer}: the two runs' index.json "
                                         f"files name another {field.replace('_', ' ')}")
                where_a = {key: i for i, key in enumerate(a["keys"])}
                where_b = {key: i for i, key in enumerate(b["keys"])}
                identical, _, _, _ = differences(a["load"]()[[where_a[k] for k in shared]], b["load"]()[[where_b[k] for k in shared]])
                counts = {}
                for key, same in zip(shared, identical.tolist()):
                    width_changed = one[key][2] != two[key][2]
                    case = ("number of plays changed" if one[key][1] != two[key][1]
                            else "padded width changed" if width_changed else "same number of plays and padded width")
                    label = f"{case}: {'identical' if same else 'differ'}"
                    counts[label] = counts.get(label, 0) + 1
                    if case == "padded width changed":
                        pair = f"{one[key][2]} to {two[key][2]}"
                        here = pairs.setdefault(str(layer), {"identical": {}, "differ": {}})["identical" if same else "differ"]
                        here[pair] = here.get(pair, 0) + 1
                by_layer[str(layer)] = dict(sorted(counts.items()))
            first_counts = next(iter(by_layer.values()), None)
            out[f"{model}, Condition {condition}"] = {
                "plays read by both runs": len(shared),
                "layers": layers,
                "counts by layer": by_layer,
                "every layer gives the same counts": all(c == first_counts for c in by_layer.values()),
                "padded widths of the plays whose width changed, by layer": {
                    layer: {kind: dict(sorted(found.items())) for kind, found in by.items()} for layer, by in pairs.items()},
            }
    return out


# ---------------------------------------------------------------------------- the effect on the head


def effect(full_check):
    """The points given up by the head on the 4B model's last layer in Condition B, trained on
    each batch's numbers, from batch4_full_check.py's results; the gap uses the unrounded values."""
    mode = full_check.get("reproduction, by reading mode")
    if not mode:
        return None
    points = {name: entry["points given up"] for name, entry in mode["points given up, by the numbers each head trains and scores on"].items()}
    scored = "the held-out-alone run's" if any(name.endswith("the held-out-alone run's") for name in points) else "batch 3's"
    three, four = points[f"trains on batch 3's, scores on {scored}"], points[f"trains on batch 4's, scores on {scored}"]
    return {"points given up, by the numbers each head trains and scores on": points,
            "scored on": scored, "trained on batch 3's": three, "trained on batch 4's": four,
            "batch 4's minus batch 3's": four - three}


# ---------------------------------------------------------------------------- the command


def batch3_numbers(path):
    """Batch 3's features.pt: its training plays' keys and numbers, then its held-out plays'."""
    import torch

    saved = torch.load(path, weights_only=True)
    return (list(saved["train_keys"]), saved["train"].float().numpy(),
            list(saved["score_keys"]), saved["score"].float().numpy())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="batch 4's full run's folder")
    ap.add_argument("--batch3-features", required=True, help="batch 3's untrained/features.pt (needs torch)")
    ap.add_argument("--rows-b", required=True, help="Condition B's rows file, the one both batches read")
    ap.add_argument("--trial-run", help="batch 4's trial folder, to compare it with the full run inside batch 4")
    ap.add_argument("--full-check", help="batch4_full_check.py's results JSON, for the effect on the head")
    ap.add_argument("--cut", type=int, default=CUT, help="the padded width the rule cuts at, in word pieces")
    ap.add_argument("--out", required=True, help="folder for regroup_check.json")
    args = ap.parse_args(argv)

    rows = dr.read_rows(args.rows_b)
    rows_sha256 = sc.sha256_of(args.rows_b)
    if rows_sha256 != ff.BATCH3_ROWS_SHA256:
        ap.error("--rows-b is not the Condition B rows file batch 3 read")
    model, condition, layer = ff.BATCH3_LAYER
    run = Path(args.run)
    source = next((s for s in ff.run_sources(run) if (s["model"], s["condition"], s["layer"]) == (model, condition, layer)), None)
    if source is None:
        ap.error(f"{run.name} holds no numbers for the {model} model, Condition {condition}, layer {layer}")
    if source["rows_sha256"] != rows_sha256:
        ap.error(f"{run.name} read another rows file than --rows-b")
    try:
        shaped = run_groups(run, rows)  # checks the full run's groups against its logged calls
    except ValueError as error:
        ap.error(str(error))
    if model not in shaped:
        ap.error(f"{run.name} holds no calls.jsonl for the {model} model")
    # Batch 3 logged no calls; its notebook read 8 plays at a time, as batch 4's full run logged.
    size = max(plays for _, plays, _ in shaped[model][condition].values())
    train_keys, train_numbers, score_keys, score_numbers = batch3_numbers(args.batch3_features)
    if train_keys != [row["play_key"] for row in rows if row["split"] == "train"]:
        ap.error("batch 3's training plays are not the rows file's training plays in file order")
    # Batch 3's word pieces come from batch 4's records, so both must have read the same model.
    metrics = Path(args.batch3_features).with_name("metrics.json")
    revision = (lr.read_json(metrics).get("setup") or {}).get("model_revision") if metrics.is_file() else None
    if revision is None:
        ap.error("batch 3's metrics.json beside --batch3-features names no model revision, so its word pieces cannot be checked")
    if revision != source["revision"]:
        ap.error(f"batch 3 read model revision {revision}, {run.name} read {source['revision']}")
    result = {
        "run": run.name,
        "rows file SHA-256": rows_sha256,
        "batch 3's features file SHA-256": sc.sha256_of(args.batch3_features),
        "model revision": {"batch 3, from its metrics.json beside features.pt": revision, "batch 4": source["revision"]},
        "head": {"model": model, "condition": condition, "layer": layer},
        "batch 3 against batch 4": regroup(
            train_keys, train_numbers, source["keys"], source["load"](), source["splits"], source["word_pieces"],
            size=size, cut=args.cut,
            score_keys=score_keys, score_numbers=score_numbers),
    }
    if args.trial_run:
        result["trial run"] = Path(args.trial_run).name
        try:
            result["inside batch 4: the trial against the full run"] = within_batch4(args.trial_run, run, rows)
        except ValueError as error:
            ap.error(f"--trial-run: {error}")
    if args.full_check:
        result["effect on the head"] = effect(json.loads(Path(args.full_check).read_text(encoding="utf-8")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "regroup_check.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    report(result)
    print("wrote", out / "regroup_check.json")
    return 1 if result["batch 3 against batch 4"]["rule"]["errors"] else 0


def report(result):
    """The tables, printed."""
    found = result["batch 3 against batch 4"]
    rule = found["rule"]
    print(f"{found['training plays']} training plays: {found['training plays identical bit for bit']} identical bit for bit, "
          f"{found['training plays that differ']} differ")
    print(f"groups: batch 3 {found['groups']['batch 3']}, batch 4 {found['groups']['batch 4']}; "
          f"last group: batch 3 {found['plays in the last group']['batch 3']} plays, batch 4 {found['plays in the last group']['batch 4']}")
    print(f"the rule at a cut of {rule['cut, word pieces']} word pieces: " + "; ".join(f"{k} {v}" for k, v in rule["predicted against found"].items())
          + f"; errors {rule['errors']}")
    print("| How the play's group changed from batch 3 to batch 4 | Training plays | Identical | Differ |")
    print("|---|---|---|---|")
    for case, entry in rule["by case"].items():
        print(f"| {case} | {entry['plays']} | {entry['identical']} | {entry['differ']} |")
    print(f"cuts with no error: {rule['cuts with no error']}; rounding blocks with no error: {rule['rounding blocks with no error']}")
    for name in ("largest difference", "relative size", "share of numbers changed"):
        s = found[f"differing plays: {name}"]
        if s:
            print(f"differing plays, {name}: largest {s['largest']:.4f}, median {s['median']:.4f}, smallest {s['smallest']:.4f}")
    alone = found.get("held-out plays, batch 3 alone against batch 4 in groups")
    if alone:
        size = alone["relative size"]
        sizes = "no finite relative size" if size is None else f"relative size median {size['median']:.4f}, largest {size['largest']:.4f}"
        print(f"held-out plays, alone against groups of 8: {alone['identical bit for bit']} of {alone['plays']} identical; "
              f"{sizes}; largest difference {alone['largest difference']['largest']:.4f}")
    for label, entry in result.get("inside batch 4: the trial against the full run", {}).items():
        counts = next(iter(entry["counts by layer"].values()), {})
        widths = entry["padded widths of the plays whose width changed, by layer"]
        pairs = {kind: sorted({pair for by in widths.values() for pair in by[kind]}) for kind in ("differ", "identical")}
        print(f"inside batch 4, {label}: {entry['plays read by both runs']} plays; {counts}; "
              f"same at every layer: {entry['every layer gives the same counts']}; "
              f"widths that changed: differ {pairs['differ']}, identical {pairs['identical']}")
    head = result.get("effect on the head")
    if head:
        three, four, gap = (head[name] for name in ("trained on batch 3's", "trained on batch 4's", "batch 4's minus batch 3's"))
        print(f"the head, scored on {head['scored on']} numbers: trained on batch 3's {three:.4f}, "
              f"on batch 4's {four:.4f}; gap {gap:.4f}")


if __name__ == "__main__":
    sys.exit(main())
