# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise NEON dispatch counts and the boundary of historical inference."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_pages_site as pages  # noqa: E402
import rebuild_leaderboard as lb  # noqa: E402
import validate_submission as validator  # noqa: E402
from neon_dispatch import DISPATCH_PROTOCOL, can_report_dispatch, observed_dispatch, winning_dispatch  # noqa: E402
from run_benchmark import RESULT_COLS, assemble_results  # noqa: E402

ARCHIVE = Path("data/apple-m1/tpn/20261225-macos-arm64-4b9f128a")


class NeonDispatchTests(unittest.TestCase):
    def test_counts(self):
        row = dict(tier="HashKeys", isa="NEON", status="ok", n=31016, queries=17 * 31016)
        self.assertEqual(observed_dispatch(row), "")
        for counts, expected in (([0] * 9, "static"), ([17] * 9, "rawdog"),
                                 ([0] * 8 + [17], "mixed"), ([16] * 9, "mixed")):
            self.assertEqual(observed_dispatch(dict(row, neon_rawdog_calls=counts)), expected)
        for counts in (None, "0" * 9, [0] * 8, [0] * 10, [False] * 9, [-1] * 9, [18] * 9, [1.0] * 9):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                observed_dispatch(dict(row, neon_rawdog_calls=counts))
        for change in (dict(isa="Scalar"), dict(tier="RawDog_SIMD"), dict(status="unsupported")):
            with self.assertRaises(ValueError):
                observed_dispatch(dict(row, neon_rawdog_calls=[0] * 9, **change))

    def test_proof_requires_known_inputs_and_agreement(self):
        directory = ROOT / ARCHIVE
        sub = json.loads((directory / "submission.json").read_bytes())
        tc = json.loads((directory / "toolchain.json").read_bytes())
        with (directory / "results.csv").open(encoding="utf-8", newline="") as stream:
            cases = {r["id"]: r for r in csv.DictReader(stream) if r["tier"] == "HashKeys" and r["isa"] == "NEON"}
        winners = [cases[k] for k in ("c01", "c24", "c25")]
        self.assertEqual(winning_dispatch(winners, sub, tc), ("static", "inferred"))
        unknown = ("unknown", None)
        self.assertEqual(winning_dispatch(winners + [cases["c00"]], sub, tc), unknown)
        incomplete = cases["c24"].copy()
        del incomplete["vertex_bits"]
        self.assertEqual(winning_dispatch([incomplete], sub, tc), unknown)
        for change in (dict(benchmarks_repo_commit=[]), dict(perfecthash_commit="a" * 40), dict(benchmarks_repo_commit="b" * 40),
                       dict(manifest_sha256="c" * 64), dict(perfecthash_applied_patches=[{}])):
            self.assertEqual(winning_dispatch(winners, dict(sub, **change), tc), unknown)
        self.assertEqual(winning_dispatch(winners, sub, dict(tc, perfecthash_source={})), unknown)
        tied = [dict(cases["c24"], neon_dispatch="static"), dict(cases["c00"], neon_dispatch="rawdog")]
        instrumented = dict(benchmarks_repo_commit="a" * 40, neon_dispatch_protocol=DISPATCH_PROTOCOL)
        self.assertEqual(winning_dispatch(tied, instrumented, instrumented), unknown)

    def test_capture_protocol(self):
        marker = dict(neon_dispatch_protocol=DISPATCH_PROTOCOL)
        self.assertFalse(can_report_dispatch(marker, marker))
        for revision in ("a4c9005d6aefc20d8de48851fb70b368d9694e6f",
                         "10D35C5895F6584ECDBC0F8E09AD5230EF8BBB35", "invalid", []):
            record = dict(marker, benchmarks_repo_commit=revision)
            self.assertFalse(can_report_dispatch(record, record))
        for revision in ("a" * 40, None):
            record = dict(marker, benchmarks_repo_commit=revision)
            self.assertTrue(can_report_dispatch(record, record))
            self.assertFalse(can_report_dispatch(record, dict(benchmarks_repo_commit=revision)))
            self.assertFalse(can_report_dispatch(record, dict(record, benchmarks_repo_commit="b" * 40)))

    def test_capture_to_leaderboard(self):
        # Replay a complete public capture in a scratch directory with synthetic counts.
        with tempfile.TemporaryDirectory() as tmp, patch.object(lb, "ROOT", Path(tmp)):
            run = lb.ROOT / ARCHIVE
            shutil.copytree(ROOT / ARCHIVE, run)
            sub = json.loads((run / "submission.json").read_bytes())
            manifest = validator.MANIFEST.read_bytes()
            digest = hashlib.sha256(manifest).hexdigest()
            self.assertEqual(lb.summarize_run(run)["hk_best_dispatch_source"], "inferred")
            extra = run / "raw/extra.jsonl"
            raw = [json.loads(line) for line in extra.read_text().splitlines()]
            neon = [r for r in raw if r["tier"] == "HashKeys" and r["isa"] == "NEON"]
            for row in neon:
                row["neon_rawdog_calls"] = [0] * 9
            # Make c00, a JIT-eligible case, the unique winner.
            winner = neon[0]
            winner["samples_ns"] = [1000] * 9
            winner["neon_rawdog_calls"] = [winner["queries"] // winner["n"]] * 9
            extra.write_text("\n".join(map(json.dumps, raw)))
            rows = assemble_results(run / "raw", json.loads(manifest), sub["cpu_display"], sub["os"], sub["affinity"])

            def validate():
                with (run / "results.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=RESULT_COLS)
                    writer.writeheader()
                    writer.writerows(rows)
                return validator.validate_run_dir(run, digest, data_root=lb.ROOT / "data")

            self.assertIn("NEON dispatch evidence", " ".join(validate()))
            self.assertEqual(lb.summarize_run(run)["hk_best_dispatch"], "unknown")
            for name in ("submission.json", "toolchain.json"):
                path = run / name
                record = json.loads(path.read_bytes())
                record["benchmarks_repo_commit"] = "a" * 40
                record["neon_dispatch_protocol"] = DISPATCH_PROTOCOL
                path.write_text(json.dumps(record))
                if name == "submission.json":
                    self.assertIn("inconsistent with recorded benchmark runner", " ".join(validate()))
            self.assertEqual(validate(), [])
            summary = lb.summarize_run(run)
            self.assertEqual(summary["hk_best_dispatch"], "rawdog")
            self.assertEqual(summary["hk_best_dispatch_source"], "observed")
            for table in (lb.render_markdown([summary], [summary]), pages.row(1, summary)):
                self.assertIn("NEON · RawDog JIT (observed)", table)
            first = next(r for r in rows if r["neon_dispatch"])
            for label in ("static", "mixed", "unknown", ""):
                first["neon_dispatch"] = label
                self.assertTrue(validate())
            first["neon_dispatch"] = "rawdog"
            del neon[0]["neon_rawdog_calls"]
            extra.write_text("\n".join(map(json.dumps, raw)))
            self.assertTrue(validate())
