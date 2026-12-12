import csv
import io
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from sideview.analysis import (
    Filter,
    compare,
    group_matches,
    kda,
    mean,
    objective,
    wilson,
)
from sideview.cli import main
from sideview.data import DataError, load
from sideview.demo import demo, sample_bytes
from sideview.render import export, html_report


def first_rows(n=2):
    reader = csv.DictReader(io.StringIO(sample_bytes().decode("utf-8-sig")))
    return [next(reader) for _ in range(12 * n)]


def encode(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


class Parsing(unittest.TestCase):
    def test_shuffle(self):
        rows = first_rows(3)
        random.Random(60).shuffle(rows)
        db = load(encode(rows))
        self.assertTrue(db.synthetic)
        self.assertEqual(len(db.games), 3)
        self.assertEqual(db.games[1].blue.picks[3].role, "bot")

    def test_reject_match(self):
        for key, value in [
            ("teamname", "name"),
            ("date", "bad"),
            ("position", "team"),
            ("side", "NA"),
            ("league", "SOLO"),
            ("kills", "0.1"),
            ("champion", ""),
            ("result", "not an integer"),
            ("gamelength", "1"),
        ]:
            rows = first_rows()
            rows[0][key] = value
            db = load(encode(rows))
            self.assertEqual(len(db.games), 1)
            self.assertEqual(sum(db.errors.values()), 1)

    def test_unknown_clubs(self):
        rows = first_rows()
        for row in rows[:6]:
            row["teamname"] = "unknown team"
        self.assertEqual(load(encode(rows)).errors, {"소속 팀 불명": 1})

    def test_more_or_fewer_rows(self):
        rows = first_rows()
        for array in (rows[1:], rows + [rows[0]], rows[:12] + rows):
            self.assertEqual(len(load(encode(array)).games), 1)

    def test_corrupt_inputs(self):
        for blob in (
            b"\0",
            b"\xff",
            b"bad",
            b"league,league\n",
            encode(first_rows()[:7]),
        ):
            with self.assertRaises(DataError):
                load(blob)
        with patch("sideview.data.MAX_BYTES", 1), self.assertRaises(DataError):
            load(sample_bytes())
        with patch("sideview.data.MAX_ROWS", 1), self.assertRaises(DataError):
            load(sample_bytes())

    def test_missing_auxiliary_values(self):
        rows = first_rows()
        rows[5]["firstbaron"] = "1"
        rows[11]["firstbaron"] = "1"
        rows[5]["wardskilled"] = "nan"
        rows[5]["golddiffat10"] = "inf"
        db = load(encode(rows))
        self.assertEqual(db.invalid_values, 3)
        for key in ("firstbaron", "wardskilled", "golddiffat10"):
            self.assertNotIn(key, db.games[0].blue.team.metrics)

    def test_short_game(self):
        rows = first_rows(1)
        for r in rows:
            r["gamelength"] = "899"
        rows[5]["golddiffat15"] = "1000"
        self.assertNotIn("golddiffat15", load(encode(rows)).games[0].blue.team.metrics)

    def test_time_order(self):
        rows = first_rows()
        for i, row in enumerate(rows):
            row["date"] = "2023-01-01 " + ("17:05:00" if i < 12 else "17:04:00")
        self.assertEqual(load(encode(rows)).games[0].key, rows[12]["gameid"])


class MatchStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = demo()
        cls.filters = Filter("NORTH")
        cls.data = compare(cls.db, cls.filters, "Orbit Blue", "Amber Fox")

    def test_counts(self):
        games, teams = group_matches(self.db, self.filters)
        self.assertEqual(sum(len(s) for s in teams.values()), 120)
        self.assertEqual(sum(m.team.win for s in teams.values() for m, _ in s), 60)
        self.assertEqual(len(self.data["direct"]), 10)
        self.assertEqual(self.data["total"], len(games))
        self.assertEqual(self.data["teams"][0]["n"], 30)
        self.assertEqual(self.data["teams"][0]["wins"], 14)
        self.assertEqual(self.data["teams"][1]["wins"], 13)

    def test_side(self):
        for side in ("Blue", "Red"):
            data = compare(
                self.db, Filter("NORTH", side=side), "Orbit Blue", "Amber Fox"
            )
            self.assertEqual(len(data["direct"]), 5)
            self.assertTrue(all(r["side"] == side for r in data["direct"]))
            self.assertEqual(data["teams"][0]["n"], 15)

    def test_filter_rules(self):
        cases = [
            ({"complete": True}, 56),
            ({"patch": "1.02"}, 15),
            ({"start": "2026-03-05", "end": "2026-03-10"}, 6),
            ({"stage": "playoffs"}, 12),
            ({"stage": "main"}, 48),
        ]
        for kwargs, count in cases:
            self.assertEqual(
                len(list(Filter("NORTH", **kwargs).select(self.db))), count
            )
        for kwargs in [
            {"start": "notadate"},
            {"stage": "bad"},
            {"start": "2026-03-05", "end": "2026-03-01"},
            {"side": "Wrong"},
            {"patch": "wrong"},
        ]:
            with self.assertRaises(DataError):
                group_matches(self.db, Filter("NORTH", **kwargs))
        with self.assertRaises(DataError):
            compare(self.db, self.filters, "x", "x")

    def test_kda_and_observed_zero(self):
        row = self.db.games[0].blue.team
        self.assertEqual(kda([row]).value, (row.kills + row.assists) / row.deaths)
        self.assertEqual(mean([None, 0, 2]).value, 1)
        self.assertEqual(mean([None, 0]).n, 1)
        self.assertIsNone(mean([None]).value)

    def test_perfect_and_kill_participation(self):
        rows = first_rows(1)
        rows[5]["deaths"] = "0"
        rows[5]["kills"] = "0"
        db = load(encode(rows))
        a, b = db.games[0].blue, db.games[0].red
        profile = compare(db, self.filters, a.team.name, b.team.name)["teams"][0]
        self.assertIsNone(profile["panel"]["경기 결과"]["팀 KDA"].value)
        self.assertTrue(all(role["kp"].n == 0 for role in profile["roles"]))

    def test_objective(self):
        a, b = self.db.games[0].blue.team, self.db.games[0].red.team
        result, conditional = objective([a, b], "firstdragon")
        self.assertEqual(result.value, 0.5)
        self.assertEqual(conditional.n, 1)
        self.assertEqual(conditional.value, (a if a.metrics["firstdragon"] else b).win)
        self.assertEqual(objective([a, b], "unavailable")[0].n, 0)

    def test_thresholds(self):
        data = compare(
            self.db,
            self.filters,
            "Orbit Blue",
            "Amber Fox",
            threshold=100,
            peer_minimum=100,
        )
        self.assertFalse(data["teams"][0]["picks"])
        self.assertFalse(data["teams"][0]["ranks"])
        self.assertEqual(self.data["teams"][0]["panel"]["경기 결과"]["블루 승률"].n, 15)

    def test_wilson(self):
        self.assertAlmostEqual(wilson(0, 10)[1], 0.27753, places=5)
        self.assertAlmostEqual(wilson(5, 10)[0], 0.23659, places=5)
        self.assertIsNone(wilson(0, 0))

    def test_exports(self):
        html = html_report(self.data, "가상 예시")
        self.assertIn("46.7%", html)
        self.assertNotIn("<script", html)
        info = export(self.data, "가상 예시").decode("utf-8-sig")
        data = list(csv.DictReader(io.StringIO(info)))
        self.assertEqual(data[0]["유효 경기"], "30")
        self.assertAlmostEqual(float(data[0]["수치"]), 14 / 30 * 100, places=5)

    def test_treat_names_as_text(self):
        rows = first_rows(1)
        for r in rows[:6]:
            r["teamname"] = "=club <b>test</b>"
        db = load(encode(rows))
        data = compare(db, self.filters, rows[0]["teamname"], rows[6]["teamname"])
        self.assertIn("&lt;b&gt;test&lt;/b&gt;", html_report(data, "<img/>"))
        self.assertNotIn("<b>test</b>", html_report(data, "<img/>"))
        self.assertIn("'=club", export(data, "sample").decode())

    def test_existing_folder(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            folder = Path(tmp) / "report"
            self.assertEqual(main(["--output", str(folder)]), 0)
            self.assertTrue((folder / "index.html").exists())
            self.assertEqual(main(["--output", str(folder)]), 2)


if __name__ == "__main__":
    unittest.main()
