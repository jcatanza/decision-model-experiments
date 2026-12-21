"""Tests of tools/crowd_forecast_check.py on tiny made-up data. No network, no real data.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
"""

import copy
import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("crowd_forecast_check", ROOT / "tools" / "crowd_forecast_check.py")
cfc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfc)

DAY = cfc.DAY_MS
T0 = cfc.utc_ms("2023-03-01")
SPLIT = cfc.utc_ms(cfc.SPLIT)
FAR = cfc.utc_ms("2024-07-04")


def market(i, created=T0, resolved_day=60, resolution="YES", creator="c1", close_day=None, **kw):
    """A made-up market. Days count from its creation; resolved_day None means unresolved."""
    m = {"id": f"m{i}", "question": f"Secret question {i}?", "creatorId": creator,
         "creatorName": "Some Name", "createdTime": created,
         "closeTime": created + (close_day or resolved_day or 400) * DAY,
         "outcomeType": "BINARY", "mechanism": "cpmm-1", "uniqueBettorCount": 99, "isResolved": False}
    if resolved_day is not None:
        m.update(isResolved=True, resolution=resolution, resolutionTime=created + resolved_day * DAY)
    m.update(kw)
    return m


def bet(mid, t, before, after, user="u0", **kw):
    b = {"id": "b", "contractId": mid, "createdTime": t, "probBefore": before, "probAfter": after,
         "userId": user, "amount": 10, "isRedemption": False,
         "fills": [{"timestamp": t, "amount": 10, "matchedBetId": None}]}
    b.update(kw)
    return b


def ten_bettors(mid, created=T0, price=0.6):
    """Ten bettors in the first 10 hours, walking the price from 0.5 to `price`."""
    steps = np.linspace(0.5, price, 11)
    return [bet(mid, created + (k + 1) * DAY // 24, float(steps[k]), float(steps[k + 1]), user=f"u{k}")
            for k in range(10)]


def rows_of(markets, bets):
    return cfc.build_questions(markets, bets)


def enters(row, look="day7", **kw):
    return cfc.left_out_at(row, look, FAR, **kw)


class TestReadingTheFiles(unittest.TestCase):
    def test_stream_reads_a_list_or_lines_whatever_the_chunk_size(self):
        rows = [{"id": i, "text": "a ], [ {\"é\" " * 3, "deep": {"x": [1, {"y": None}]}} for i in range(7)]
        for text in (json.dumps(rows), json.dumps(rows, indent=2, ensure_ascii=False),
                     "\n".join(json.dumps(r) for r in rows)):
            for size in (1, 5, 64, 10_000):
                with self.subTest(size=size):
                    got = list(cfc.stream_objects(io.BytesIO(text.encode()), read_chars=size))
                    self.assertEqual(got, rows)
        self.assertEqual(list(cfc.stream_objects(io.BytesIO(b"[]"))), [])

    def test_stream_refuses_a_broken_file(self):
        for text in (b'[{"id": 1}, {"id": 2', b'[{"id": 1}, 5]', b'["a"]'):
            with self.assertRaises(ValueError):
                list(cfc.stream_objects(io.BytesIO(text)))
        with self.assertRaises(ValueError):   # one object that never ends
            list(cfc.stream_objects(io.BytesIO(b'{"all": [' + b"1," * 500), read_chars=10, max_chars=100))

    def zip_of(self, *names, link=None):
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, "w") as z:
            for name in names:
                z.writestr(name, "[]")
            if link:
                info = zipfile.ZipInfo(link)
                info.external_attr = 0o120777 << 16
                z.writestr(info, "elsewhere")
        return zipfile.ZipFile(raw)

    def test_only_data_files_inside_the_folder_pass(self):
        z = self.zip_of("dump/a.json", "__MACOSX/dump/._a.json", "dump/.DS_Store", "b.jsonl")
        self.assertEqual([i.filename for i in cfc.data_members(z)], ["dump/a.json", "b.jsonl"])
        for bad in ("run.py", "a.sh", "../a.json", "x/../../a.json", "/etc/a.json", "C:/a.json", "noending"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                cfc.data_members(self.zip_of("ok.json", bad))
        with self.assertRaises(ValueError):
            cfc.data_members(self.zip_of("ok.json", link="link.json"))
        with self.assertRaises(ValueError):
            cfc.data_members(self.zip_of(".DS_Store"))

    def test_times_must_be_numbers(self):
        self.assertEqual(cfc.as_ms(1700000000000.0), 1700000000000)
        self.assertIsNone(cfc.as_ms(None))
        for bad in ("2023-07-01", True, [1]):
            with self.assertRaises(ValueError):
                cfc.as_ms(bad)


class TestQuestionState(unittest.TestCase):
    def test_market_filter(self):
        self.assertEqual(cfc.read_market(market(1))[0], "kept")
        self.assertEqual(cfc.read_market(market(1, outcomeType="MULTIPLE_CHOICE"))[0], "not a yes-or-no question")
        for change in ({"mechanism": "dpm-2"}, {"token": "CASH"}):
            self.assertEqual(cfc.read_market(market(1, **change))[0],
                             "not the standard play-money market maker")
        self.assertEqual(cfc.read_market(market(1, creatorId=None))[0],
                         "record lacks an id, a creator or a creation time")
        self.assertEqual(cfc.read_market(market(1, resolutionTime=None))[0], "resolved with no resolution time")

    def test_outcomes(self):
        for m, want in ((market(1), "YES"), (market(1, resolution="NO"), "NO"),
                        (market(1, resolution="CANCEL"), "other"), (market(1, resolution="MKT"), "other"),
                        (market(1, resolved_day=None), "unresolved")):
            self.assertEqual(cfc.read_market(m)[1].outcome, want)

    def test_fill_time(self):
        t = T0 + 5
        self.assertEqual(cfc.fill_time(bet("m1", t, .5, .6)), t)
        self.assertIsNone(cfc.fill_time(bet("m1", t, .5, .5, isRedemption=True)))
        self.assertIsNone(cfc.fill_time(bet("m1", t, .5, .5, isAnte=True)))
        self.assertIsNone(cfc.fill_time(bet("m1", t, .5, .5, isLiquidityProvision=True)))
        # An order that nothing has filled, whatever its amount says.
        self.assertIsNone(cfc.fill_time(bet("m1", t, .5, .5, limitProb=.4, fills=[], amount=10)))
        # An order filled later: the first fill counts, in any order of the list.
        fills = [{"timestamp": t + 90, "amount": 2}, {"timestamp": t + 50, "amount": 1}, {"timestamp": t, "amount": 0}]
        self.assertEqual(cfc.fill_time(bet("m1", t, .5, .5, limitProb=.4, fills=fills)), t + 50)
        # An old plain bet carries no list of fills.
        old = bet("m1", t, .5, .6)
        del old["fills"]
        self.assertEqual(cfc.fill_time(old), t)
        self.assertIsNone(cfc.fill_time({**old, "limitProb": .4}))

    def test_price_is_the_last_one_strictly_before_the_decision_time(self):
        t7 = T0 + 7 * DAY
        bets = ten_bettors("m1") + [bet("m1", t7 - 1, .6, .7), bet("m1", t7, .7, .9), bet("m1", t7 + 5, .9, .2)]
        for order in (bets, bets[::-1]):
            row = rows_of([market(1)], order)[0][0]
            self.assertEqual(row["looks"]["day7"]["price"], .7)
            self.assertEqual(row["looks"]["day7"]["check_next_price"], .7)
            self.assertAlmostEqual(row["looks"]["day1"]["price"], .6)
            self.assertEqual(row["looks"]["day30"]["price"], .2)

    def test_a_price_outside_0_to_1_carries_no_forecast(self):
        bad = [bet("m1", T0 + DAY + k, .6, wrong) for k, wrong in enumerate((1.5, -.2, None, float("nan")))]
        rows, summary = rows_of([market(1)], ten_bettors("m1") + bad)
        self.assertAlmostEqual(rows[0]["looks"]["day7"]["price"], .6)
        self.assertEqual(summary["bets_with_a_price_missing_or_outside_0_to_1"], 4)

    def test_what_the_two_files_hold_is_counted(self):
        markets = [market(1, cfmmConversionTime=T0 + 90 * DAY), market(2, created=T0 + DAY), market(3, outcomeType="POLL")]
        bets = [bet("m1", T0 + 5, .5, .6), bet("m3", T0 + 1, .5, .5), bet("gone", T0 + 9, .5, .6),
                bet("m2", T0 + 7, .5, .5, isLiquidityProvision=True)]
        _, got = rows_of(markets, bets)
        self.assertEqual((got["bets_in_file"], got["bets_on_these_questions"]), (4, 2))
        self.assertEqual(got["bets_on_markets_missing_from_the_markets_file"], 1)
        self.assertEqual(got["records_that_only_add_money_to_a_market"], 1)
        self.assertEqual((got["first_bet_utc"], got["last_bet_ms"]), (cfc.iso(T0 + 1), T0 + 9))
        self.assertEqual(got["questions_converted_from_the_older_type"], 1)
        self.assertEqual(got["last_creation_of_a_converted_question_utc"], cfc.iso(T0))
        self.assertIsNone(rows_of([market(2)], bets)[1]["last_creation_of_a_converted_question_utc"])

    def test_bets_that_share_a_millisecond_are_chained(self):
        t = T0 + DAY
        chain = [(.5, .55), (.55, .62), (.62, .62), (.62, .7)]
        for order in (chain, chain[::-1], [chain[2], chain[0], chain[3], chain[1]]):
            self.assertEqual(cfc.chain_end(order, 1), .7)
            self.assertEqual(cfc.chain_end(order, 0), .5)
            row = rows_of([market(1)], [bet("m1", t, b, a) for b, a in order])[0][0]
            self.assertEqual(row["looks"]["day7"]["price"], .7)
        self.assertEqual(cfc.chain_end([(.4, .4), (.4, .4)], 1), .4)

    def test_no_text_name_or_bettor_is_saved(self):
        rows, _ = rows_of([market(1)], ten_bettors("m1"))
        text = json.dumps(rows)
        for hidden in ("Secret", "Some Name", '"u3"'):
            self.assertNotIn(hidden, text)


class TestNothingLaterCounts(unittest.TestCase):
    """What happens after the decision time cannot change inclusion or forecast."""

    def setUp(self):
        self.t7 = T0 + 7 * DAY
        self.market = market(1)
        self.bets = ten_bettors("m1")
        self.base = rows_of([self.market], self.bets)[0][0]
        self.assertIsNone(enters(self.base))

    def state(self, m, bets):
        row = rows_of([m], bets)[0][0]
        seen = dict(row["looks"]["day7"])
        seen.pop("check_next_price")     # a data check, read by no forecast or filter
        return enters(row), seen

    def same(self, m, bets):
        self.assertEqual(self.state(m, bets), self.state(self.market, self.bets))

    def test_later_bets_and_bettors(self):
        later = [bet("m1", self.t7 + k, .6, .99, user=f"new{k}") for k in range(50)]
        self.same(self.market, self.bets + later)
        self.same(self.market, later + self.bets)

    def test_nine_bettors_stay_nine_whatever_comes_later(self):
        nine = self.bets[:9]
        self.assertEqual(self.state(self.market, nine)[0], "fewer than 10 bettors")
        later = [bet("m1", self.t7, .59, .7, user="tenth"),
                 # Placed before the decision time, first filled after it.
                 bet("m1", self.t7 - DAY, .59, .59, user="order", limitProb=.4,
                     fills=[{"timestamp": self.t7 + 9, "amount": 4}], amount=4),
                 bet("m1", self.t7 - DAY, .59, .59, user="paired", isRedemption=True)]
        reason, seen = self.state(self.market, nine + later)
        self.assertEqual((reason, seen["bettors"]), ("fewer than 10 bettors", 9))
        # The same order, filled in time, makes the tenth.
        later[1]["fills"].append({"timestamp": self.t7 - 5, "amount": 1})
        self.assertIsNone(self.state(self.market, nine + later)[0])

    def test_one_bettor_ten_times_is_one_bettor(self):
        many = [dict(b, userId="u0") for b in self.bets]
        self.assertEqual(self.state(self.market, many)[1]["bettors"], 1)

    def test_final_counts_in_the_markets_file(self):
        for value in (0, 3, 100000, None):
            self.same(dict(self.market, uniqueBettorCount=value, volume=value, probability=.01), self.bets)

    def test_later_close_date_edits(self):
        for when in (self.t7 + 1, self.t7 + 3 * DAY, T0 + 900 * DAY, None):
            self.same(dict(self.market, closeTime=when), self.bets)
        closed = dict(self.market, closeTime=self.t7)
        self.assertEqual(self.state(closed, self.bets)[0], "closed for betting")
        # The run that ignores the close date enters it whatever the date says.
        for when in (T0 + 1, self.t7, self.t7 + 1, None):
            row = rows_of([dict(self.market, closeTime=when)], self.bets)[0][0]
            self.assertIsNone(enters(row, use_close=False))

    def test_later_resolution_time_and_outcome(self):
        for day, resolution in ((7.001, "NO"), (8, "YES"), (300, "CANCEL"), (900, "MKT")):
            m = dict(self.market, resolution=resolution, resolutionTime=T0 + int(day * DAY))
            self.same(m, self.bets)
        self.same(market(1, resolved_day=None), self.bets)
        early = dict(self.market, resolutionTime=self.t7)
        self.assertEqual(self.state(early, self.bets)[0], "already resolved")

    def test_an_older_market_counts_as_the_standard_type_only_once_converted(self):
        for when, want in ((self.t7, None), (self.t7 + 1, "still the older market type")):
            m = dict(self.market, cfmmConversionTime=when)
            self.assertEqual(self.state(m, self.bets)[0], want)

    def test_a_decision_time_after_the_bets_file_ends(self):
        self.assertIsNone(cfc.left_out_at(self.base, "day7", self.t7))
        self.assertEqual(cfc.left_out_at(self.base, "day7", self.t7 - 1),
                         "decision time after the bets file ends")


class TestSets(unittest.TestCase):
    def row(self, i, created, resolved, outcome="YES", close=None, bettors=10, creator="c"):
        looks = {k: {"t": created + d * DAY, "price": .5, "price_time": created, "bettors": bettors,
                     "check_next_price": .5} for k, d in cfc.LOOKS.items()}
        return {"id": f"m{i}", "creator": creator, "created": created, "close": close,
                "resolved": resolved, "outcome": outcome, "converted": None, "looks": looks}

    def test_the_date_line_uses_both_times_for_the_fitting_set(self):
        d = SPLIT - 7 * DAY     # created then, decided exactly at the split
        rows = [self.row(1, d - DAY, SPLIT - 1), self.row(2, d - DAY, SPLIT),
                self.row(3, d, SPLIT + DAY), self.row(4, d - 1, SPLIT + DAY),
                self.row(5, d, None, "unresolved"), self.row(6, d - 9 * DAY, SPLIT - DAY, "other"),
                self.row(7, d, SPLIT + DAY, "NO", close=d + DAY), self.row(8, d, SPLIT + DAY, bettors=9)]
        rows[6]["looks"]["day7"]["price_time"] = d + 2 * DAY     # a bet after its close date
        got = cfc.choose(rows, "day7", FAR, SPLIT)
        self.assertEqual([r["id"] for r in got["fitting"]], ["m1"])
        self.assertEqual([r["id"] for r in got["held_out"]], ["m3"])
        counts = got["counts"]
        self.assertEqual(counts["entered"], 6)
        self.assertEqual(counts["left_out_at_the_decision_time"],
                         {"closed for betting": 1, "fewer than 10 bettors": 1})
        self.assertEqual(counts["closed_ones_with_a_bet_after_their_close_date"], 1)
        self.assertEqual(counts["entered_by_side_and_outcome"]["between"],
                         {"YES": 2, "NO": 0, "other": 0, "unresolved": 0})
        self.assertEqual(counts["entered_by_side_creation_month_and_outcome"]["held_out"],
                         {"2023-06": {"YES": 1, "NO": 0, "other": 0, "unresolved": 1}})
        self.assertEqual([r["id"] for r in cfc.choose(rows, "day7", FAR, SPLIT, False)["held_out"]],
                         ["m3", "m7"])


class TestRules(unittest.TestCase):
    def test_payoff_signs(self):
        p, y = np.array([0.3, 0.3, 0.3]), np.array([1.0, 0.0, 1.0])
        self.assertTrue(np.allclose(cfc.payoff(np.array([1, -1, 0]), p, y), [0.7, 0.3, 0.0]))
        self.assertTrue(np.allclose(cfc.payoff(np.array([-1, 1, 1]), p, y), [-0.7, -0.3, 0.7]))

    def test_bins_and_calibration_rule(self):
        p = np.array([0.05, 0.05, 0.05, 0.05, 0.95, 0.95])
        y = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
        rates = cfc.fit_bins(p, y, np)
        self.assertAlmostEqual(rates[0], 0.5)
        self.assertAlmostEqual(rates[9], 1.0)
        self.assertTrue(np.isnan(rates[4]))
        # Bin 0 says 0.5 against a price of 0.05: bet yes. Bin 9 says 1.0 against
        # 0.95: a margin of 0.04 bets yes, 0.10 does not. Empty bin 4: no bet.
        asked = np.array([0.05, 0.95, 0.45])
        self.assertEqual(cfc.decide_calibration(rates, asked, 0.04, np).tolist(), [1, 1, 0])
        self.assertEqual(cfc.decide_calibration(rates, asked, 0.10, np).tolist(), [1, 0, 0])
        self.assertEqual(cfc.bin_index(np.array([0.0, 0.1, 0.999, 1.0]), np).tolist(), [0, 1, 9, 9])

    def test_long_shot_rule(self):
        d = cfc.decide_longshot(np.array([0.05, 0.5, 0.95, 0.1]), 0.1, np)
        self.assertEqual(d.tolist(), [-1, 0, 1, 0])
        self.assertEqual(cfc.decide_longshot(np.array([0.01, 0.99]), 0.0, np).tolist(), [0, 0])

    def test_recalibration_recovers_known_curve(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0.02, 0.98, 20000)
        q = cfc.apply_recalibration(1.5, 0.3, p, np)
        y = (rng.uniform(size=p.size) < q).astype(float)
        a, b = cfc.fit_recalibration(p, y, np)
        self.assertAlmostEqual(a, 1.5, delta=0.08)
        self.assertAlmostEqual(b, 0.3, delta=0.06)
        a, b = cfc.fit_recalibration(np.array([0.2, 0.8]), np.array([0.0, 1.0]), np)
        self.assertTrue(np.isfinite(a) and np.isfinite(b))

    def test_recalibration_settles_where_a_full_step_overshoots(self):
        # Few YES outcomes whatever the price: undamped steps ran off to about
        # 200 million on 7 of these 20 samples.
        for seed in range(20):
            rng = np.random.default_rng(seed)
            p = rng.uniform(0.001, 0.999, 300)
            y = (rng.uniform(size=300) < cfc.apply_recalibration(0.05, -3, p, np)).astype(float)
            a, b = cfc.fit_recalibration(p, y, np)
            q = cfc.apply_recalibration(a, b, p, np)
            with self.subTest(seed=seed):
                self.assertLess(abs(a), 2)
                self.assertAlmostEqual(q.mean(), y.mean(), places=6)     # true at the best fit
                self.assertAlmostEqual(((q - y) * cfc.logit(p, np)).mean(), 0, places=6)

    def test_time_folds_are_consecutive_blocks(self):
        key = np.array([50, 10, 40, 20, 30, 60, 70, 80, 90, 100])
        fold = cfc.time_folds(key, np)
        self.assertEqual(fold[np.argsort(key)].tolist(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])

    def test_cross_check_picks_the_paying_setting_and_breaks_ties_toward_fewer_bets(self):
        # Long shots at p = 0.05 never come true; everything else is fair and pays 0.
        p = np.array([0.05] * 10 + [0.5] * 10)
        y = np.array([0.0] * 10 + [1.0, 0.0] * 5)
        best, scores = cfc.cross_check("long_shot", p, y, cfc.time_folds(np.arange(20), np), np)
        self.assertEqual(best, 0.10)   # 0.10 to 0.50 all score the same; 0.10 bets least
        self.assertGreater(scores[0.10], scores[0.0])


class TestScoring(unittest.TestCase):
    def test_bootstrap_redraws_whole_creators(self):
        v, ones = np.arange(30, dtype=float), np.ones(30)
        c = np.repeat(np.arange(6), 5)
        totals = cfc.resampled_totals([v, ones], c, np, n_boot=450)
        self.assertEqual(totals.shape, (450, 2))
        self.assertTrue(np.array_equal(totals, cfc.resampled_totals([v, ones], c, np, n_boot=450)))
        self.assertTrue(np.allclose(totals[:, 1], 30))      # six creators of five questions each
        # The creators' sums are 10, 35, 60, 85, 110 and 135, so whole creators sum to a multiple of 5.
        self.assertTrue(np.allclose(totals[:, 0] % 5, 0))
        one = cfc.resampled_totals([v, ones], np.zeros(30), np, n_boot=50)
        self.assertTrue(np.allclose(one, [v.sum(), 30]))    # one creator: every sample is the whole
        # Its spread matches the exact spread of the mean of redrawn creators.
        per = np.array([v[c == k].mean() for k in range(6)])
        many = cfc.resampled_totals([v, ones], c, np, n_boot=20000)
        self.assertAlmostEqual((many[:, 0] / many[:, 1]).std(), per.std() / 6 ** .5, delta=0.05)

    def test_ratio_leaves_out_samples_with_no_bet(self):
        got = cfc.ratio_summary(np.array([1., 0., 3.]), np.array([2., 0., 3.]), .7, np)
        self.assertEqual((got["mean"], got["samples_left_out"]), (.7, 1))
        self.assertTrue(.5 <= got["low"] <= got["high"] <= 1)
        got = cfc.ratio_summary(np.zeros(3), np.zeros(3), None, np)
        self.assertEqual((got["low"], got["samples_left_out"]), (None, 3))

    def test_score_by_hand(self):
        def row(i, price, outcome):
            return {"id": str(i), "creator": f"c{i}", "created": T0, "outcome": outcome,
                    "looks": {"day7": {"price": price}}}
        rows = [row(1, .2, "NO"), row(2, .9, "NO"), row(3, .5, "YES"), row(4, .6, "YES")]
        fitted = {"a": 1.0, "b": 0.0, "yes_share": .5, "record": {"settings": dict.fromkeys(cfc.RULES, .1)},
                  "decide": {"calibration": lambda p: np.array([-1, 0, 1, 0]),
                             "long_shot": lambda p: np.zeros(4, dtype=int),
                             "recalibration": lambda p: np.array([1, 1, 1, 1])}}
        got = cfc.score(rows, "day7", fitted, np, n_boot=500)
        self.assertAlmostEqual(got["crowd_brier"]["mean"], (.04 + .81 + .25 + .16) / 4)
        self.assertAlmostEqual(got["recalibrated_minus_crowd_brier"]["mean"], 0)
        rule = got["rules"]["calibration"]
        self.assertEqual((rule["bets"], rule["bets_yes"], rule["bets_no"]), (2, 1, 1))
        self.assertAlmostEqual(rule["payoff_per_question"]["mean"], (.2 + .5) / 4)
        self.assertAlmostEqual(rule["payoff_per_bet"]["mean"], (.2 + .5) / 2)
        none = got["rules"]["long_shot"]
        self.assertEqual((none["bets"], none["payoff_per_question"]["mean"], none["payoff_per_bet"]["mean"]),
                         (0, 0.0, None))
        self.assertIsNone(none["smallest_detectable_mean_payoff"])
        with redirect_stdout(io.StringIO()) as text:
            cfc.print_scores("made up", got)
        self.assertIn("detectable none", text.getvalue())
        every = got["rules"]["recalibration"]["payoff_per_question"]
        self.assertAlmostEqual(every["mean"], (-.2 - .9 + .5 + .4) / 4)
        self.assertEqual(every, got["bet_yes_on_every_question"])
        self.assertAlmostEqual(got["smallest_detectable_mean_payoff_betting_on_every_question"],
                               2.8016 * every["se"], places=4)
        self.assertEqual(sum(b["questions"] for b in got["calibration_table"]), 4)

    def test_against_always_no_by_hand(self):
        def row(i, price, outcome):
            return {"id": str(i), "creator": f"c{i}", "created": T0, "outcome": outcome,
                    "looks": {"day7": {"price": price}}}
        # Always betting no pays .2, .9, -.5 on the three resolved ones: .6 in all.
        rows = [row(1, .2, "NO"), row(2, .9, "NO"), row(3, .5, "YES")]
        fitted = {"decide": {"calibration": lambda p: -np.ones(len(p), dtype=int),
                             "long_shot": lambda p: np.zeros(len(p), dtype=int),
                             "recalibration": lambda p: np.where(p == .5, 1, -1)}}
        got = cfc.against_always_no(rows, "day7", fitted, np, n_boot=300)
        self.assertAlmostEqual(got["always_bet_no"]["mean"], .6 / 3)
        minus = got["rule_minus_always_bet_no"]
        self.assertEqual((minus["calibration"]["mean"], minus["calibration"]["low"]), (0, 0))
        self.assertAlmostEqual(minus["long_shot"]["mean"], -.6 / 3)
        self.assertAlmostEqual(minus["recalibration"]["mean"], 1 / 3)     # yes pays .5 where no pays -.5
        # Two unresolved ones: the no bets on them would have to lose .3 each. The N/A one counts nowhere.
        entered = rows + [row(4, .3, "unresolved"), row(5, .5, "unresolved"), row(6, .4, "other")]
        got = cfc.weight_of_unresolved(entered, "day7", fitted, np)
        self.assertEqual((got["entered"], got["unresolved"], got["other"]), (6, 2, 1))
        no = got["rules"]["always_bet_no"]
        self.assertEqual(no["bets_on_unresolved"], 2)
        self.assertAlmostEqual(no["mean_loss_per_unresolved_bet_that_cancels_it"], .3)
        self.assertIsNone(got["rules"]["long_shot"]["mean_loss_per_unresolved_bet_that_cancels_it"])

    def test_price_moves_use_questions_still_unresolved_at_day_30(self):
        def row(i, resolved_day, seven, thirty, outcome):
            return {"creator": f"c{i}", "outcome": outcome,
                    "resolved": None if resolved_day is None else T0 + resolved_day * DAY,
                    "looks": {"day7": {"price": seven}, "day30": {"t": T0 + 30 * DAY, "price": thirty}}}
        rows = [row(1, 40, .5, .3, "NO"), row(2, 50, .5, .4, "YES"), row(3, 20, .5, .9, "YES"),
                row(4, 60, .5, .9, "other"), row(5, None, .5, .45, "unresolved")]
        got = cfc.price_moves(rows, FAR, np, n_boot=100)
        self.assertEqual({k: v["questions"] for k, v in got.items()},
                         {"later_resolved_yes_or_no": 2, "unresolved": 1})
        self.assertAlmostEqual(got["later_resolved_yes_or_no"]["mean_move"]["mean"], -.15)
        self.assertEqual(cfc.price_moves(rows, T0, np, n_boot=100), {})

    def test_reading(self):
        def scored(*lows):
            return {"rules": {r: {"payoff_per_question": {"low": x}} for r, x in zip(cfc.RULES, lows)}}
        self.assertEqual(cfc.reading(scored(-.1, 0.0, -.2))["reading"], "no room found by simple rules")
        self.assertEqual(cfc.reading(scored(-.1, .001, -.2)),
                         {"reading": "room found", "rules_with_a_range_above_zero": ["long_shot"]})


class TestEndToEnd(unittest.TestCase):
    """Two made-up zip files, read and scored as the real ones will be."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data, self.out = Path(self.tmp.name) / "dumps", Path(self.tmp.name) / "out"
        self.data.mkdir()
        # The crowd overprices long shots: at a price of 0.1 only 2% come true.
        rng = np.random.default_rng(7)
        self.markets, self.bets = [], []
        for i in range(600):
            created = T0 - 60 * DAY + i * 460 * DAY // 600
            price = .1 if i % 3 == 0 else float(rng.uniform(.3, .7))
            yes = rng.uniform() < (.02 if price == .1 else price)
            self.markets.append(market(i, created, resolved_day=40, resolution="YES" if yes else "NO",
                                       creator=f"c{i % 30}"))
            self.bets += ten_bettors(f"m{i}", created, price)
        self.markets.append(market(9001, T0 + 200 * DAY, resolved_day=None))
        self.bets += ten_bettors("m9001", T0 + 200 * DAY)
        self.markets.append(market(9002, outcomeType="POLL"))
        self.bets.append(bet("m9002", FAR, .5, .5))
        self.write(self.markets, self.bets)

    def write(self, markets, bets):
        lines = []
        for name, records in ((cfc.MARKETS_ZIP, markets), (cfc.BETS_ZIP, bets)):
            with zipfile.ZipFile(self.data / name, "w", zipfile.ZIP_DEFLATED) as z:
                half = len(records) // 2
                z.writestr("part1.json", json.dumps(records[:half]))
                z.writestr("part2.json", json.dumps(records[half:]))
            path = self.data / name
            lines.append(f"{name} | {path.stat().st_size} | {cfc.sha256_file(path)} | made up")
        (self.data / "MANIFEST.txt").write_text("Made-up files\n\nfile | bytes | SHA-256\n" + "\n".join(lines) + "\n")

    def run_both(self):
        with redirect_stdout(io.StringIO()):
            cfc.main(["list", str(self.data)])
            summary = cfc.extract(self.data, self.out)
            return summary, cfc.analyse(self.out, n_boot=400)

    def test_the_whole_check(self):
        summary, results = self.run_both()
        self.assertEqual((summary["questions"], summary["bets_in_file"], summary["bets_on_these_questions"]),
                         (601, 6011, 6010))
        self.assertEqual(summary["last_bet_utc"], "2024-07-04T00:00:00+00:00")
        r = results["looks"]["day7"]
        held = [m for m in self.markets[:600] if m["createdTime"] + 7 * DAY >= SPLIT]
        fitting = [m for m in self.markets[:600] if m["resolutionTime"] < SPLIT]
        self.assertEqual(r["held_out"]["questions"], len(held))
        self.assertEqual(r["fitting"]["questions"], len(fitting))
        self.assertEqual({k: v["questions"] for k, v in r["price_check"].items()},
                         {"fitting": len(fitting), "held_out": len(held)})
        self.assertEqual(r["counts"]["entered_by_side_and_outcome"]["held_out"]["unresolved"], 1)
        old = [m for m in held if m["createdTime"] < cfc.utc_ms(cfc.OLDER_BEFORE)]
        self.assertLess(len(old), len(held))
        self.assertEqual(r["held_out_created_before_2024"]["questions"], len(old))
        long_shot = r["held_out"]["rules"]["long_shot"]
        self.assertGreater(long_shot["setting"], 0)
        self.assertGreater(long_shot["payoff_per_question"]["mean"], 0)
        self.assertTrue(long_shot["payoff_per_question"]["low"] <= long_shot["payoff_per_question"]["mean"]
                        <= long_shot["payoff_per_question"]["high"])
        self.assertIn(results["reading"]["reading"], ("room found", "no room found by simple rules"))
        after = results["after_the_results"]
        extra = after["looks"]["day7"]["held_out"]
        self.assertEqual((extra["questions"], extra["unresolved"]["entered"]), (len(held), len(held) + 1))
        for rule in cfc.RULES:
            self.assertAlmostEqual(
                extra["always_bet_no"]["mean"] + extra["rule_minus_always_bet_no"][rule]["mean"],
                r["held_out"]["rules"][rule]["payoff_per_question"]["mean"])
        # No market here was converted, so keeping converted ones changes nothing.
        self.assertEqual(after["converted_markets_kept"], r)
        # The file that a report commits names no question, creator or bettor.
        saved = (self.out / "results.json").read_text()
        for m in self.markets:
            self.assertNotIn(f'"{m["id"]}"', saved)
            self.assertNotIn(f'"{m["creatorId"]}"', saved)
        self.assertNotIn("Secret", saved)
        self.assertTrue((self.out / "results.json").exists())
        self.assertTrue((self.out / "calibration.png").exists())

    def test_held_out_outcomes_cannot_change_the_fitted_rules(self):
        _, first = self.run_both()
        flipped = copy.deepcopy(self.markets)
        for m in flipped:
            if m.get("resolution") and m["resolutionTime"] >= SPLIT:
                m["resolution"] = "NO" if m["resolution"] == "YES" else "YES"
        self.write(flipped, self.bets)
        _, second = self.run_both()
        for look in cfc.LOOKS:
            self.assertEqual(first["looks"][look]["fitting"], second["looks"][look]["fitting"])
        self.assertNotEqual(first["looks"]["day7"]["held_out"]["crowd_brier"],
                            second["looks"]["day7"]["held_out"]["crowd_brier"])

    def test_a_changed_file_stops_the_run(self):
        self.run_both()
        with (self.data / cfc.BETS_ZIP).open("ab") as f:
            f.write(b"x")
        with self.assertRaises(SystemExit):
            cfc.extract(self.data, self.out)
        with (self.out / "questions.jsonl").open("a") as f:
            f.write("{}\n")
        with self.assertRaises(SystemExit):
            cfc.analyse(self.out)


if __name__ == "__main__":
    unittest.main()
