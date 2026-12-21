"""Tests of tools/forecastbench_practice_check.py on made-up data. No network, no real data.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
"""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
_spec = importlib.util.spec_from_file_location(
    "forecastbench_practice_check", ROOT / "tools" / "forecastbench_practice_check.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)
crowd, fb = pc.crowd, pc.fb

FEW = (1.0, 100.0, float("inf"))


def made_up(n=300, k=6, text_effect=0.0, tilt=0.0, seed=0, per_event=2):
    """Prices, text numbers and answers. The true log-odds are the price's, plus the effects."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k)) * 3 + 5
    p = rng.uniform(0.03, 0.97, n)
    z = crowd.logit(p, np) + tilt + text_effect * (x[:, 0] - 5) / 3
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(float)
    events = np.array([f"e{i // per_event:04d}" for i in range(n)])
    return x, p, y, events


class TestFolds(unittest.TestCase):
    def test_whole_events_and_even_sizes(self):
        events = np.array(["a"] * 25 + ["b"] * 14 + [f"s{i}" for i in range(161)])
        for seed in (3407, (3407, 2)):
            fold = pc.deal(events, seed, np)
            for e in np.unique(events):
                self.assertEqual(len(set(fold[events == e])), 1)
            self.assertLessEqual(np.ptp(np.bincount(fold, minlength=5)), 25)
            np.testing.assert_array_equal(fold, pc.deal(events, seed, np))
        self.assertTrue((pc.deal(events, 1, np) != pc.deal(events, 2, np)).any())


    def test_wider_events_join_alike_texts_and_keep_old_events(self):
        x = np.array([[1.0, 0], [0.9, 0.1], [0, 1.0], [0, 1.0], [-1.0, 0.0], [-1.0, -1.0]])
        events = np.array(["a", "b", "c", "a", "d", "e"])        # a joins b and c; d and e stay apart
        wide = pc.wider_events(events, x, np)
        self.assertEqual(len(set(wide[:4])), 1)
        self.assertEqual(len(set(wide)), 3)


class TestTextRule(unittest.TestCase):
    def test_an_infinite_penalty_is_the_price_rule(self):
        x, p, y, _ = made_up(tilt=-0.5)
        forecast, fits, _ = pc.text_path(x, p, y, FEW, np)
        a, b = crowd.fit_recalibration(p, y, np)
        np.testing.assert_allclose(forecast(float("inf"), x, p), crowd.apply_recalibration(a, b, p, np), atol=1e-12)
        self.assertFalse(fits[float("inf")][:-2].any())

    def test_a_very_strong_penalty_comes_close_to_the_price_rule(self):
        x, p, y, _ = made_up(text_effect=1.0)
        a, b = crowd.fit_recalibration(p, y, np)
        forecast, _, _ = pc.text_path(x, p, y, [1e9], np)
        np.testing.assert_allclose(forecast(1e9, x, p), crowd.apply_recalibration(a, b, p, np), atol=1e-5)

    def test_the_fit_has_a_zero_slope(self):
        x, p, y, _ = made_up(text_effect=1.0)
        mean, sd = pc.standardizer(x, np)
        z = (x - mean) / sd
        w = pc.fit_text_curve(z, p, y, 10.0, np)
        q = 1 / (1 + np.exp(-(z @ w[:-2] + w[-2] * crowd.logit(p, np) + w[-1])))
        np.testing.assert_allclose(z.T @ (q - y) + 10.0 * w[:-2], 0, atol=1e-6)
        self.assertAlmostEqual(float((q - y).sum()), 0, places=4)      # no penalty of note on b

    def test_warm_starts_do_not_change_a_fit(self):
        x, p, y, _ = made_up(text_effect=1.0)
        path, _, _ = pc.text_path(x, p, y, pc.PENALTIES, np)
        alone, _, _ = pc.text_path(x, p, y, [30.0], np)
        np.testing.assert_allclose(path(30.0, x, p), alone(30.0, x, p), atol=1e-8)

    def test_standardizing_uses_the_training_part_only(self):
        x, p, y, _ = made_up(text_effect=1.0)
        forecast, _, (mean, _) = pc.text_path(x[:200], p[:200], y[:200], [10.0], np)
        np.testing.assert_allclose(mean, x[:200].mean(axis=0))
        together = forecast(10.0, x[200:], p[200:])
        np.testing.assert_allclose(together[:1], forecast(10.0, x[200:201], p[200:201]))

    def test_a_column_that_never_varies_is_harmless(self):
        x, p, y, _ = made_up()
        x[:, 2] = 4.0
        forecast, _, _ = pc.text_path(x, p, y, [10.0], np)
        self.assertTrue(np.isfinite(forecast(10.0, x, p)).all())


class TestSettings(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(pc.choose_penalty({1.0: 0.2, 100.0: 0.2, float("inf"): 0.3}), 100.0)
        p, y = np.array([0.5, 0.5]), np.array([1.0, 0.0])
        self.assertEqual(pc.choose_margin(np.array([0.9, 0.9]), p, y, np)[0], 0.20)   # every margin gains 0

    def test_the_margin_with_the_highest_mean_gain_wins(self):
        p = np.array([0.5, 0.5, 0.5])
        q, y = np.array([0.555, 0.52, 0.52]), np.array([1.0, 0.0, 0.0])
        margin, scores = pc.choose_margin(q, p, y, np)
        self.assertEqual(margin, 0.05)
        self.assertAlmostEqual(scores[0.0], -0.5 / 3)
        self.assertAlmostEqual(scores[0.05], 0.5 / 3)

    def test_the_answers_of_a_held_out_fold_never_reach_its_own_forecasts(self):
        x, p, y, events = made_up(n=160, text_effect=1.0)
        with mock.patch.object(pc, "PENALTIES", FEW):
            one = pc.nested(x, p, y, events, 3407, np)
            held = one["fold"] == 2
            flipped = np.where(held, 1 - y, y)
            two = pc.nested(x, p, flipped, events, 3407, np)
        for name in ("q_price", "q_text", "d_price", "d_text"):
            np.testing.assert_array_equal(one[name][held], two[name][held])
        self.assertEqual(one["settings"][2], two["settings"][2])
        self.assertTrue((one["q_text"][~held] != two["q_text"][~held]).any())


class TestScores(unittest.TestCase):
    def one_deal(self, x, p, y, events):
        with mock.patch.object(pc, "PENALTIES", FEW):
            return pc.nested(x, p, y, events, 3407, np)

    def test_text_that_matters_is_found_and_text_that_does_not_is_not(self):
        x, p, y, events = made_up(n=900, text_effect=2.0)
        s = pc.score(p, y, events, self.one_deal(x, p, y, events), np, n_boot=300)
        d = s["brier_differences"]["text rule minus price rule"]
        self.assertLess(d["high"], 0)
        self.assertEqual(pc.reading(d), "the text improves on the price")
        self.assertGreater(s["gain"]["text rule"]["low"], 0)
        x, p, y, events = made_up(n=900, text_effect=0.0)
        s = pc.score(p, y, events, self.one_deal(x, p, y, events), np, n_boot=300)
        self.assertNotEqual(pc.reading(s["brier_differences"]["text rule minus price rule"]),
                            "the text improves on the price")

    def test_figures_worked_by_hand(self):
        p, y = np.array([0.4, 0.4, 0.8]), np.array([1.0, 0.0, 1.0])
        deal = {"q_price": np.array([0.3, 0.3, 0.9]), "q_text": np.array([0.5, 0.2, 0.8]),
                "d_price": np.array([-1, -1, 1]), "d_text": np.array([1, -1, 0])}
        s = pc.score(p, y, np.array(["a", "a", "b"]), deal, np, n_boot=50)
        self.assertAlmostEqual(s["brier"]["crowd's price"]["mean"], (0.36 + 0.16 + 0.04) / 3)
        self.assertAlmostEqual(s["brier"]["price rule"]["mean"], (0.49 + 0.09 + 0.01) / 3)
        self.assertAlmostEqual(s["brier"]["text rule"]["mean"], (0.25 + 0.04 + 0.04) / 3)
        self.assertAlmostEqual(s["brier_differences"]["text rule minus price rule"]["mean"], (0.33 - 0.59) / 3)
        self.assertEqual(s["gain"]["never betting"]["mean"], 0)
        self.assertAlmostEqual(s["gain"]["always betting no"]["mean"], (-0.6 + 0.4 - 0.2) / 3)
        self.assertAlmostEqual(s["gain"]["price rule"]["mean"], (-0.6 + 0.4 + 0.2) / 3)
        self.assertAlmostEqual(s["gain"]["text rule"]["mean"], (0.6 + 0.4 + 0) / 3)
        self.assertAlmostEqual(s["gain_minus_always_no"]["text rule"]["mean"], 1.4 / 3)
        self.assertEqual(s["bets"]["text rule"], {"yes": 1, "no": 1, "none": 1})
        self.assertEqual((s["questions"], s["events"], s["answered yes"]), (3, 2, 2))
        only = pc.score(p, y, np.array(["a", "a", "b"]), deal, np, n_boot=50, keep=np.array([True, True, False]))
        self.assertAlmostEqual(only["gain"]["always betting no"]["mean"], -0.1)
        self.assertEqual(only["events"], 1)

    def test_the_calibration_table(self):
        p, y = np.array([0.05, 0.07, 0.95]), np.array([0.0, 1.0, 1.0])
        t = pc.calibration_table(p, y, np.array(["a", "b", "c"]), np, n_boot=50)
        self.assertEqual([r["questions"] for r in t], [2] + [0] * 8 + [1])
        self.assertAlmostEqual(t[0]["share answered yes"]["mean"], 0.5)
        self.assertAlmostEqual(t[0]["share minus price"]["mean"], 0.44)

    def test_the_reading(self):
        self.assertEqual(pc.reading({"mean": 0.0, "low": -1, "high": 1}), "the text adds little beyond the price")
        self.assertEqual(pc.reading({"mean": 0.001, "low": 0.0005, "high": 1}),
                         "the text adds little beyond the price")
        self.assertEqual(pc.reading({"mean": -0.001, "low": -0.002, "high": 0.0}), "not separated")
        self.assertEqual(pc.reading({"mean": -0.001, "low": -0.002, "high": -0.0001}),
                         "the text improves on the price")

    def test_the_best_simple_rule(self):
        gains = {b: {"mean": m} for b, m in zip(pc.BETTORS, (0.0, 0.02, 0.02, -0.01))}
        self.assertEqual(pc.best_simple_rule(gains), "always betting no")
        self.assertEqual(pc.best_simple_rule({b: {"mean": -0.1 if b != "never betting" else 0.0} for b in pc.BETTORS}),
                         "never betting")


class TestFinalRules(unittest.TestCase):
    def test_the_saved_numbers_give_the_same_forecasts(self):
        x, p, y, events = made_up(n=300, text_effect=2.0, tilt=-0.4)
        fold = pc.deal(events, 3407, np)
        with mock.patch.object(pc, "PENALTIES", FEW):
            chosen = pc.choose_settings(x, p, y, fold, np)
        rules = json.loads(json.dumps(pc.fit_final(x, p, y, chosen, np)))
        self.assertIn("weights", rules["text rule"])
        forecast, _, _ = pc.text_path(x, p, y, [rules["text rule"]["penalty"]], np)
        used = pc.apply_final(rules, p, x, np)
        np.testing.assert_allclose(used["q_text"], forecast(rules["text rule"]["penalty"], x, p), atol=1e-8)
        a, b = crowd.fit_recalibration(p, y, np)
        np.testing.assert_allclose(used["q_price"], crowd.apply_recalibration(a, b, p, np), atol=1e-8)
        self.assertLessEqual(set(np.unique(used["d_text"])), {-1, 0, 1})

    def test_no_text_weights_are_saved_when_the_price_rule_wins(self):
        x, p, y, events = made_up(n=200)
        with mock.patch.object(pc, "PENALTIES", (float("inf"),)):
            chosen = pc.choose_settings(x, p, y, pc.deal(events, 3407, np), np)
        rules = pc.fit_final(x, p, y, chosen, np)
        self.assertNotIn("weights", rules["text rule"])
        used = pc.apply_final(rules, p, x, np)
        np.testing.assert_allclose(used["q_text"], used["q_price"], atol=1e-12)


class TestWarningSigns(unittest.TestCase):
    def test_deadlines_in_the_wording(self):
        for text, day in (
                ("Will it rain?", None), ("Will it rain in 2025?", "2025-12-31"),
                ("Will it rain before 2026?", "2025-12-31"), ("Will it rain in October 2025?", "2025-10-31"),
                ("Will it rain on February 3, 2026?", "2026-02-03"), ("Will it rain by 28 Feb 2026?", "2026-02-28"),
                ("Will Ann win the 2024-25 season?", "2025-12-31"),
                ("Will it rain by 2026-02-15?", "2026-02-15"), ("Will it rain by 3 February 2026?", "2026-02-03"),
                ("Will it rain on the 3rd of February 2026?", "2026-02-03"),
                ("Will it rain in the 2025-10 period?", "2025-12-31"),
                ("Between May 1 2025 and June 30th, 2025, will it rain?", "2025-06-30")):
            with self.subTest(text=text):
                self.assertEqual(pc.wording_deadline(text), day)

    def test_the_two_sets(self):
        q = {"question": "Will it rain in 2025?", "decided": "2025-06-01", "close": "2026-01-31"}
        self.assertEqual(pc.known_early(q, "2025-12-31"), (False, False))
        self.assertEqual(pc.known_early(q, "2026-01-02"), (False, True))
        self.assertEqual(pc.known_early(dict(q, decided="2025-12-31"), "2026-01-02"), (True, True))
        self.assertEqual(pc.known_early(dict(q, question="Rain?", close="2025-06-01"), "2025-06-01"), (True, True))


class TestWholeCheck(unittest.TestCase):
    def test_from_files_to_results(self):
        from test_forecastbench_count import POISON, answer, question, write_data
        rng = np.random.default_rng(5)
        names = ["abcdefghij"[i % 10] * (i + 3) for i in range(120)]
        early = [question(f"q{i:03d}", "2025-02-20", "2025-12-31", price=str(round(rng.uniform(0.05, 0.95), 3)),
                          source=("manifold", "polymarket")[i % 2], text=f"Will item {name} win?",
                          url=f"https://example.org/{name}")
                 for i, name in enumerate(names)]
        late = [question("sealed", "2026-03-05", "2026-06-30", price="0.5")]
        done = [answer(q["id"], "2025-05-01", float(rng.uniform() < 0.4), q["source"]) for q in early]
        done.append(answer("sealed", "2026-05-01", POISON))
        with tempfile.TemporaryDirectory() as t:
            data = write_data(Path(t) / "data", {"2025-03-02-llm.json": early, "2026-03-15-llm.json": late},
                              {"2025-03-02_resolution_set.json": done})
            records, events = pc.practice_records(data)
            self.assertEqual(len(records), 120)
            self.assertEqual(len(set(events.values())), 120)
            emb_dir, out = Path(t) / "emb", Path(t) / "out"
            emb_dir.mkdir()
            stem = emb_dir / f"minilm_l6_v2_{pc.EMBED_NAME}"
            np.save(f"{stem}_emb.npy", rng.normal(size=(120, 5)).astype(np.float32))
            np.save(f"{stem}_lengths.npy", np.arange(200, 320))
            meta = {"model": pc.MODEL_ID, "revision": pc.MODEL_REVISION, "max_tokens": 256, "rows": 120,
                    "keys_sha256": hashlib.sha256("\n".join(pc.text_keys(records)).encode()).hexdigest(),
                    "emb_sha256": hashlib.sha256(Path(f"{stem}_emb.npy").read_bytes()).hexdigest()}
            stem.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
            with mock.patch.object(pc, "PENALTIES", FEW), \
                    mock.patch.object(pc.analyse, "__defaults__", (200, (1, 2))):
                r = pc.check(data, emb_dir, out)
            self.assertEqual(r["main deal"]["questions"], 120)
            self.assertEqual(set(r["by source site"]), {"manifold", "polymarket"})
            self.assertEqual(sum(s["questions"] for s in r["by source site"].values()), 120)
            self.assertEqual(r["text"]["texts longer than 256 word pieces"], 63)
            self.assertEqual(len(r["other deals"]["deals"]), 2)
            added = r["added after the results"]["text rule's Brier score by penalty, one cross-check"]
            self.assertEqual(set(added), {"1.0", "100.0", "text weights exactly zero"})
            saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["fitted rules"]["sha256"],
                             hashlib.sha256((out / "fitted_rules.json").read_bytes()).hexdigest())
            text = "".join((out / f).read_text(encoding="utf-8")
                           for f in ("results.json", "forecasts.jsonl", "fitted_rules.json"))
            for never in ("Will item", "sealed\"", str(POISON), "example.org"):
                self.assertNotIn(never, text)
            self.assertEqual(len((out / "forecasts.jsonl").read_text(encoding="utf-8").splitlines()), 120)
            for chart in ("calibration.png", "scores.png"):
                self.assertGreater((out / chart).stat().st_size, 5000)
            meta["keys_sha256"] = "0" * 64
            stem.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                pc.load_embeddings(emb_dir, records, np)


if __name__ == "__main__":
    unittest.main()
