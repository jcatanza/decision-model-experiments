"""Tests for the decision model's rows. They use made-up plays only and call no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests

Three tests compare the wording with the earlier study's own code at commit aab8729. They look for
that study's folder checkpoint7/nfl-fourth-down in EARLIER_STUDY_DIR, or else beside this
repository, and are skipped when it is absent. They read only its code and its prompt draft.
"""

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calibration import nfl4th_calibration as cal  # noqa: E402
from decision_model import make_rows as mr  # noqa: E402
from decision_model import rows as dr  # noqa: E402

NAN = float("nan")
TRY, FG, PUNT = dr.TRY, dr.FIELD_GOAL, dr.PUNT

# The earlier study's files at commit aab8729, by SHA-256.
EARLIER_FILES = {
    "cases/build_cases.py": "3b55fdf3419a74989ebe5811fb22669869315b6e54effa8cd03b1c3a4d38e0f2",
    "football_prompt_draft_2026-11-07.txt": "8886ff1fabcc5441904c09ffd3c53f78fa9fb15716ad9c2e833f4a1abcc3178b",
}


def earlier_study():
    """The earlier study's folder checkpoint7/nfl-fourth-down, or None."""
    env = os.environ.get("EARLIER_STUDY_DIR")
    path = Path(env) if env else (
        ROOT.parent / "energy-efficient-ai-nfl-fourth-down-decisions" / "checkpoint7" / "nfl-fourth-down"
    )
    return path if (path / "cases" / "build_cases.py").is_file() else None


def import_earlier(name, path):
    """Import one of the earlier study's modules without writing bytecode into its folder."""
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = before


# Each made-up game has six plays, one per yard line below; the punt is offered from 31 yards on.
YARDLINES = (20, 30, 31, 45, 50, 75)
PLAY_TYPES = ("run", "field_goal", "punt", "pass", "no_play", "punt")


def made_up_tables(n_games=10):
    """Made-up published, components and play-by-play tables: n_games games of six plays, plus a
    2026 play that must be dropped. In each game, play 100's best action is the field goal (gap
    2 points, between), and the others vary."""
    pub, comp, pbp = [], [], []
    for g in range(n_games):
        game = f"2025_{1 + g // 5:02d}_H{g:02d}_A{g:02d}"
        for i, y in enumerate(YARDLINES):
            pid = 100 + 10 * i
            go, fg = 0.40 + 0.01 * ((g + i) % 7), 0.42 - 0.02 * (i % 3)
            punt = 0.38 + 0.03 * ((g * i) % 4) if y >= 31 else NAN
            pub.append((game, pid, 0.0, go, punt, fg))
            comp.append((game, pid, 0.30 + 0.05 * i, 0.90 - 0.1 * i, go, fg, punt))
            home, away = 17 + g % 3, 14
            pbp.append(
                (game, float(pid), 4, PLAY_TYPES[i], 0.0, 0.0, 0.0, None, None, f"H{g:02d}",
                 f"H{g:02d}", f"A{g:02d}", home, away, home - away,
                 1 + i % 4, 60 * (i + 1) + 5, 1 + i, y, 3 - i)
            )
    pub.append(("2026_01_XXX_YYY", 1, 0.0, 0.5, 0.4, 0.3))
    published = pd.DataFrame(pub, columns=["game_id", "play_id", "go_boost", "go_wp", "punt_wp", "fg_wp"])
    components = pd.DataFrame(
        comp, columns=["game_id", "play_id", "first_down_prob", "fg_make_prob", "go_wp", "fg_wp", "punt_wp"]
    )
    columns = cal.PBP_COLUMNS + dr.SITUATION_COLUMNS
    return published, components, pd.DataFrame(pbp, columns=columns)


def made_up_table(**kw):
    return dr.play_table(*made_up_tables(**kw), expected=None)


class TestWording(unittest.TestCase):
    def test_the_prompt_drafts_example(self):
        # the example numbers of the earlier study's prompt draft, lines 9 to 14 and 20 to 22
        want = (
            "Game situation:\n"
            "- Quarter: 4\n"
            "- Time left in the quarter: 5:00\n"
            "- Down and distance: 4th and 2\n"
            "- Field position: opponent's 35-yard line\n"
            "- Score: your team trails by 3 points\n"
            "\n"
            "Estimates from a statistical model:\n"
            "- Chance of making the first down: 55%\n"
            "- Chance the field goal is good: 52%"
        )
        self.assertEqual(dr.render_state(4, 300, 2, 35, -3, 0.55, 0.52), want)

    def test_formats(self):
        self.assertEqual(dr.fmt_time(65.0), "1:05")
        self.assertEqual(dr.fmt_time(900), "15:00")
        self.assertEqual(dr.fmt_time(0), "0:00")
        self.assertEqual(dr.fmt_field_position(1), "opponent's 1-yard line")
        self.assertEqual(dr.fmt_field_position(49), "opponent's 49-yard line")
        self.assertEqual(dr.fmt_field_position(50), "50-yard line")
        self.assertEqual(dr.fmt_field_position(51), "own 49-yard line")
        self.assertEqual(dr.fmt_field_position(99.0), "own 1-yard line")
        self.assertEqual(dr.fmt_score(0), "tied")
        self.assertEqual(dr.fmt_score(1), "your team leads by 1 point")
        self.assertEqual(dr.fmt_score(-14), "your team trails by 14 points")
        self.assertEqual(dr.pct0(0.07), "7")
        self.assertEqual(dr.pct0(0.004), "0")
        self.assertEqual(dr.pct0(0.999), "100")

    def test_what_condition_b_cannot_state_stops_the_run(self):
        with self.assertRaises(ValueError):
            dr.render_state(5, 300, 2, 35, -3, 0.55, 0.52)  # overtime
        with self.assertRaises(ValueError):
            dr.render_state(4, 300, 2, 35, -3, NAN, 0.52)
        with self.assertRaises(ValueError):
            dr.render_state(4, 300, 2, 0, -3, 0.55, 0.52)

    @unittest.skipUnless(earlier_study(), "the earlier study's folder is not here")
    def test_the_wording_matches_build_cases(self):
        """render_state against build_cases.render_prompts' Condition B prompt ("components") and
        Condition A prompt ("none"), on made-up plays."""
        folder = earlier_study()
        for name, want in EARLIER_FILES.items():
            got = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            self.assertEqual(got, want, f"{name} differs from commit aab8729")
        bc = import_earlier("earlier_build_cases", folder / "cases" / "build_cases.py")
        templates = bc.load_templates(bc.PROMPT_DRAFT)
        rng = np.random.default_rng(7)
        cases = 0
        for quarter in (1, 2, 3, 4):
            for seconds in (0, 9, 60, 299, 300, 901.0):
                for yard in (1, 9, 30, 31, 49, 50, 51, 99):
                    for diff in (-21, -1, 0, 1, 8):
                        fd, fgp = rng.uniform(0, 1, 2)
                        fd = float(rng.choice([fd, 0.125, 0.995, 0.0]))
                        options = list(dr.ACTIONS) if yard >= 31 else [TRY, FG]
                        wp = {a: 0.5 for a in options} | ({} if PUNT in options else {PUNT: None})
                        case = {
                            "actions": options, "quarter": quarter, "quarter_seconds": seconds,
                            "ydstogo": 1 + yard % 12, "yardline_100": yard, "score_differential": diff,
                            "first_down_prob": fd, "fg_make_prob": float(fgp), "wp": wp,
                        }
                        prompts = bc.render_prompts(templates, case)
                        for condition, earlier in (("B", "components"), ("A", "none")):
                            prompt = prompts[earlier]
                            block = prompt[prompt.index("Game situation:"):prompt.index("Reply with JSON")]
                            mine = dr.render_state(quarter, seconds, 1 + yard % 12, yard, diff, fd,
                                                   float(fgp), condition)
                            self.assertEqual(block.strip(), mine)
                            cases += 1
        self.assertEqual(cases, 2 * 960)

    def test_condition_a_is_condition_b_without_the_estimates(self):
        b = dr.render_state(4, 125, 3, 36, -1, 0.55, 0.52, "B")
        a = dr.render_state(4, 125, 3, 36, -1, 0.55, 0.52, "A")
        self.assertEqual(b, a + "\n\n" + dr.ESTIMATES_BLOCK.format(first_down_pct="55", field_goal_pct="52"))
        self.assertNotIn("%", a)
        self.assertNotIn("Estimates", a)
        self.assertEqual(dr.render_state(4, 125, 3, 36, -1, 0.55, 0.52), b)  # B stays the default

    def test_an_unknown_condition_stops_the_run(self):
        with self.assertRaises(ValueError):
            dr.render_state(4, 125, 3, 36, -1, 0.55, 0.52, "C")
        with self.assertRaises(ValueError):  # Condition A still checks the chances
            dr.render_state(4, 125, 3, 36, -1, NAN, 0.52, "A")

    @unittest.skipUnless(earlier_study(), "the earlier study's folder is not here")
    def test_the_action_descriptions_match_the_prompt_draft(self):
        folder = earlier_study()
        draft = (folder / "football_prompt_draft_2026-11-07.txt").read_text(encoding="utf-8")
        for name, text in dr.DESCRIPTIONS.items():
            self.assertIn(f"\n- {name}: {text}\n", draft)


class TestPlayTable(unittest.TestCase):
    def test_options_follow_the_30_yard_rule(self):
        table, info = made_up_table()
        for y, opts in zip(table.yardline_100, table.options):
            self.assertEqual(opts, list(dr.ACTIONS) if y > 30 else [TRY, FG])
        self.assertEqual(info["punt rule disagreements"], {"published file": 0, "components file": 0})
        self.assertFalse(table.play_key.str.startswith("2026").any())

    def test_gold_is_the_best_offered_action(self):
        table, _ = made_up_table()
        for r in table.to_dict("records"):
            wp = dr.win_probabilities(r)
            self.assertEqual(r["gold"], max(wp, key=wp.get))
        first = table.set_index("play_key").loc["2025_01_H00_A00:100"]
        # go 0.40, field goal 0.42, no punt at the 20: the field goal, 2 points better
        self.assertEqual(first["gold"], FG)
        self.assertEqual(first["kind"], "between")

    def test_a_disagreement_with_the_components_file_is_counted(self):
        published, components, pbp = made_up_tables()
        components.loc[1, "punt_wp"] = 0.3  # a punt estimate at the 30
        _, info = dr.play_table(published, components, pbp, expected=None)
        self.assertEqual(info["punt rule disagreements"]["components file"], 1)

    def test_a_disagreement_with_the_published_file_stops_the_run(self):
        published, components, pbp = made_up_tables()
        published.loc[1, "punt_wp"] = 0.3  # a punt win probability at the 30
        with self.assertRaises(ValueError):
            dr.play_table(published, components, pbp, expected=None)

    def test_a_missing_situation_stops_the_run(self):
        published, components, pbp = made_up_tables()
        pbp.loc[0, "ydstogo"] = NAN
        with self.assertRaises(ValueError):
            dr.play_table(published, components, pbp, expected=None)

    def test_the_reproduction_check_runs_by_default(self):
        with self.assertRaises(ValueError):  # made-up plays are not the earlier study's 3,355
            dr.play_table(*made_up_tables())


class TestRows(unittest.TestCase):
    def setUp(self):
        self.table, _ = made_up_table(n_games=20)
        self.rows = dr.make_rows(self.table, trial_plays=5)

    def test_fields_and_wording(self):
        self.assertEqual(len(self.rows), 120)
        for row, r in zip(self.rows, self.table.to_dict("records")):
            self.assertEqual(tuple(row), dr.ROW_FIELDS)
            self.assertEqual(row["play_key"], f"{r['game_id']}:{r['play_id']}")
            self.assertEqual([o["name"] for o in row["options"]], r["options"])
            self.assertEqual([o["description"] for o in row["options"]], [dr.DESCRIPTIONS[a] for a in r["options"]])
            self.assertEqual(row["gold"], r["gold"])
            self.assertEqual(sorted(row["train_order"]), sorted(r["options"]))
            self.assertEqual(row["state"], dr.render_state(
                r["qtr"], r["quarter_seconds_remaining"], r["ydstogo"], r["yardline_100"],
                r["score_differential"], r["first_down_prob"], r["fg_make_prob"]))

    def test_no_win_probability_and_no_number(self):
        text = dr.rows_text(self.rows)
        for word in ("wp", "win", "best", "kind", "gap", "coach"):
            self.assertNotIn(word, text.lower())
        for row in self.rows:
            for v in row.values():
                self.assertFalse(isinstance(v, (int, float)) and not isinstance(v, bool))

    def test_split_by_game(self):
        sides = {}
        for row in self.rows:
            sides.setdefault(row["game_id"], set()).add(row["split"])
        self.assertTrue(all(len(s) == 1 for s in sides.values()))
        held = [g for g, s in sides.items() if s == {"heldout"}]
        self.assertEqual(len(held), 4)  # 20% of 20 games
        trial = [row for row in self.rows if row["trial"]]
        self.assertEqual(len(trial), 5)
        self.assertTrue(all(row["split"] == "heldout" for row in trial))

    def test_the_draws_follow_the_documented_order(self):
        rng = np.random.default_rng(dr.SPLIT_SEED)
        games = sorted(set(self.table.game_id))
        held = set(rng.choice(games, size=4, replace=False).tolist())
        index = [i for i, g in enumerate(self.table.game_id) if g in held]
        trial = {index[i] for i in rng.choice(len(index), size=5, replace=False).tolist()}
        orders = [rng.permutation(o).tolist() for o in self.table.options]
        self.assertEqual({r["game_id"] for r in self.rows if r["split"] == "heldout"}, held)
        self.assertEqual({i for i, r in enumerate(self.rows) if r["trial"]}, trial)
        self.assertEqual([r["train_order"] for r in self.rows], orders)

    def test_the_same_seed_gives_the_same_rows(self):
        self.assertEqual(dr.rows_text(dr.make_rows(self.table, trial_plays=5)), dr.rows_text(self.rows))

    def test_check_rows_catches_broken_rows(self):
        def broken(change):
            rows = json.loads(json.dumps(self.rows))
            change(rows)
            with self.assertRaises(ValueError):
                dr.check_rows(rows, trial_plays=5)

        broken(lambda rs: rs[0].update(go_wp=0.5))  # an extra field
        broken(lambda rs: rs[0].update(gold="kneel"))
        broken(lambda rs: rs[0].update(train_order=rs[0]["train_order"][:1]))
        broken(lambda rs: rs[0].update(split="heldout" if rs[0]["split"] == "train" else "train"))
        broken(lambda rs: next(r for r in rs if r["split"] == "train").update(trial=True))
        broken(lambda rs: rs[0].update(state=rs[0]["state"] + "\n- Win probability: 50%"))

    def test_too_few_held_out_plays_for_the_trial(self):
        with self.assertRaises(ValueError):
            dr.make_rows(self.table, trial_plays=1000)


class TestFiles(unittest.TestCase):
    def test_condition_a_rows_differ_from_condition_b_only_in_the_state(self):
        table, _ = made_up_table(n_games=20)
        rows_b = dr.make_rows(table, trial_plays=5)
        rows_a = dr.make_rows(table, trial_plays=5, condition="A")
        self.assertEqual(len(rows_a), len(rows_b))
        for a, b in zip(rows_a, rows_b):
            self.assertEqual({k: v for k, v in a.items() if k != "state"},
                             {k: v for k, v in b.items() if k != "state"})
            self.assertTrue(b["state"].startswith(a["state"] + "\n\nEstimates from a statistical model:"))
            self.assertNotIn("%", a["state"])

    def test_check_rows_catches_an_estimate_in_condition_a(self):
        with self.assertRaises(ValueError):
            dr.check_rows(dr.make_rows(made_up_table(n_games=20)[0], trial_plays=5), trial_plays=5,
                          condition="A")  # Condition B's states

    def test_build_writes_the_rows_and_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = mr.build(*made_up_tables(n_games=20), tmp, expected=None, trial_plays=5)
            path = Path(tmp, dr.ROWS_NAME)
            raw = path.read_bytes()
            saved = json.loads(Path(tmp, dr.SUMMARY_NAME).read_text(encoding="utf-8"))
            rows = dr.read_rows(path)
        self.assertEqual(saved, summary)
        self.assertEqual(summary["rows file SHA-256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(len(raw.decode("utf-8").splitlines()), 120)
        self.assertEqual(summary["plays"], {"train": 96, "heldout": 24, "trial": 5, "all": 120})
        self.assertEqual(summary["games"]["train"] + summary["games"]["heldout"], 20)
        self.assertEqual(summary["games"]["heldout"], 4)
        for split in ("train", "heldout", "all"):
            self.assertEqual(sum(summary["gold answers"][split].values()), summary["plays"][split])
        self.assertEqual(summary["plays with 2 options"], 40)  # the plays at the 20 and the 30
        self.assertEqual(summary["plays with 3 options"], 80)
        self.assertEqual(summary["punt rule disagreements"], {"published file": 0, "components file": 0})
        self.assertEqual(len(rows), 120)
        self.assertEqual((summary["condition"], summary["rows file"]), ("B", "rows_2025_condB.jsonl"))

    def test_build_names_condition_a_files_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = mr.build(*made_up_tables(n_games=20), tmp, expected=None, trial_plays=5, condition="A")
            names = sorted(f.name for f in Path(tmp).iterdir())
            rows = dr.read_rows(Path(tmp, "rows_2025_condA.jsonl"))
        self.assertEqual(names, ["rows_2025_condA.jsonl", "rows_summary_condA.json"])
        self.assertEqual((summary["condition"], summary["rows file"]), ("A", "rows_2025_condA.jsonl"))
        self.assertTrue(all("%" not in r["state"] for r in rows))


if __name__ == "__main__":
    unittest.main()
