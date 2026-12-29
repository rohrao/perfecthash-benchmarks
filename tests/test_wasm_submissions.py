# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise browser submissions and the two leaderboard check modes offline."""
import csv
import hashlib
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rebuild_leaderboard as leaderboard  # noqa: E402
import validate_submission as validator  # noqa: E402


def set_ns(row, ns):
    row.update(ns_per_key=str(ns), min_ns_per_key=str(ns * 0.8), q1_ns_per_key=str(ns * 0.9),
               q3_ns_per_key=str(ns * 1.1), gkeys_per_s=f"{1 / ns:.6f}")


class WasmFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for module in (validator, leaderboard):
            root = patch.object(module, "ROOT", self.root)
            root.start()
            self.addCleanup(root.stop)
        self.run_dir = self.root / "data-wasm/apple-iphone-16-pro/octocat/20261229-ios-webkit-045bdaf6"
        metadata = dict(schema_version="1.0.0", platform_slug="apple-iphone-16-pro",
                        device_display="Apple iPhone 16 Pro (A18 Pro)", os="iOS", browser_engine="Safari (WebKit)")
        self.sub = dict(metadata, track="wasm", device_category="mobile", github_user="octocat",
                        github_user_id=12345, submitted_utc="2026-12-29T18:30:00Z",
                        perfecthash_commit="045bdaf655153351bf48e8f914cd6669ca29354b",
                        dataset_id="hologram-31016", number_of_keys=31016, key_bits=32, preset_id="standard",
                        layout_id="fastrange", primary_hash="XorShiftMultiplyRX", simd128=True,
                        oracle_verified=True, edge_challenge_verified=True, chm_table=None)
        self.env = dict(metadata, hardware_concurrency=6, wasm_simd128=True, cross_origin_isolated=False,
                        screen_logical="393x852", device_pixel_ratio=3, webgl_renderer_hint="Apple GPU",
                        ua_platform_hint="iOS", ua_model_hint=None, plausibility_flags=[])
        self.rows = []
        for tier, ns, graph, name in (
            ("Generic_WASM_Chm01", 3, "FastRange", "XorShiftMultiplyRX"),
            ("RawDog_WASM_SIMD128", 1, "FastRange", "XorShiftMultiplyRX"),
            ("RawDog_WASM_Scalar", 2, "FastRange", "XorShiftMultiplyRX"),
            ("AOT_WASM_SIMD128", 5, "FastRange", "XorShiftMultiplyRX"),
            ("Baseline_WASM_FlatHash", 6, "LinearProbe50", "Fibonacci"),
            ("CompactPilot_WASM", 4, "CompactPilot", "SplitMix64Pilot"),
            ("Baseline_JS_Map", 8, "JSMap", "EngineHash"),
            ("Baseline_WASM_BinarySearch", 10, "SortedArray", "LowerBound"),
        ):
            for contract in ("throughput", "latency"):
                if tier == "RawDog_WASM_SIMD128" and contract == "latency":
                    continue
                simd = tier.endswith("SIMD128")
                row = dict(cpu=self.sub["device_display"], os="iOS", fixture="hologram-31016", n="31016",
                           graph=graph, bits="16" if graph == "FastRange" else "32", hash=name,
                           elements="65152" if graph == "FastRange" else "31016", contract=contract,
                           tier=tier, width="4" if simd else "1",
                           isa="wasm-simd128" if simd else ("JS" if graph == "JSMap" else "wasm32"),
                           samples="7", queries="256")
                set_ns(row, ns if contract == "throughput" else 2 * ns)
                self.rows.append(row)

    def write(self, run_dir=None):
        run = run_dir or self.run_dir
        run.mkdir(parents=True, exist_ok=True)
        for name, obj in (("submission.json", self.sub), ("wasm_environment.json", self.env)):
            (run / name).write_text(json.dumps(obj), encoding="utf-8")
        with (run / "results.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=validator.RESULT_COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)


class WasmLeaderboardTests(WasmFixture):
    def setUp(self):
        super().setUp()
        self.wasm = self.root / "data-wasm"
        self.readme = self.root / "README.md"
        self.readme.write_text(leaderboard.BEGIN_MARKER + "\n" + leaderboard.END_MARKER, encoding="utf-8")
        self.write()

    def rebuild(self, *args):
        with patch.object(sys, "argv", ["rebuild_leaderboard.py", *args]):
            leaderboard.main()

    def test_separate_contracts_and_baselines(self):
        for row in self.rows:
            if row["tier"] == "Baseline_JS_Map":
                set_ns(row, 0.6)
            if row["tier"] == "RawDog_WASM_Scalar" and row["contract"] == "latency":
                set_ns(row, 0.8)
        self.write()
        summary = leaderboard.summarize_wasm_run(self.run_dir)
        self.assertEqual(summary["best_ns"], 1)
        self.assertEqual(summary["best_tier"], "RawDog_WASM_SIMD128")
        self.assertEqual(summary["rawdog_simd128_ns"], 1)
        self.assertEqual(summary["rawdog_scalar_ns"], 2)
        self.assertEqual(summary["compact_pilot_ns"], 4)
        self.assertEqual(summary["best_latency_ns"], 0.8)
        self.assertEqual(summary["best_latency_tier"], "RawDog_WASM_Scalar")
        self.assertEqual(summary["vs_js_map"], 0.6)
        self.rows = [r for r in self.rows if r["tier"] not in ("Baseline_JS_Map", "CompactPilot_WASM")]
        self.write()
        summary = leaderboard.summarize_wasm_run(self.run_dir)
        self.assertIsNone(summary["vs_js_map"])
        self.assertIsNone(summary["compact_pilot_ns"])

    def test_additive_runs_rebuild_and_strict_sync(self):
        self.rebuild()
        native = {p: p.read_bytes() for p in [self.readme, *(self.root / "data").glob("*.*")]}
        snapshots = {p: p.read_bytes() for p in self.wasm.glob("*.*") if p.suffix in (".json", ".csv")}
        self.assertEqual(len(snapshots), 4)
        for path in snapshots:
            path.unlink()
        self.rebuild("--check")
        self.assertFalse(any(path.exists() for path in snapshots))
        with self.assertRaisesRegex(SystemExit, "data-wasm"):
            self.rebuild("--check-wasm")
        self.rebuild()

        # An additive PR does not refresh the snapshots or change native files.
        self.sub.update(github_user="another-user", github_user_id=999)
        for row in self.rows:
            if row["tier"] == "RawDog_WASM_SIMD128" and row["contract"] == "throughput":
                set_ns(row, 0.5)
        other = self.run_dir.parents[1] / self.sub["github_user"] / self.run_dir.name
        self.write(other)
        self.rebuild("--check")
        self.assertEqual(snapshots, {p: p.read_bytes() for p in snapshots})
        with self.assertRaisesRegex(SystemExit, "data-wasm"):
            self.rebuild("--check", "--check-wasm")
        self.rebuild()
        self.rebuild("--check-wasm")
        self.assertEqual(native, {p: p.read_bytes() for p in native})
        for name, count in (("all_runs", 2), ("leaderboard", 1)):
            records = json.loads((self.wasm / f"{name}.json").read_bytes())
            self.assertEqual(len(records), count)
            with (self.wasm / f"{name}.csv").open(encoding="utf-8", newline="") as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual([r["rel_path"] for r in rows], [r["rel_path"] for r in records])
            self.assertEqual([float(r["best_ns"]) for r in rows], [r["best_ns"] for r in records])
        winner, = records
        self.assertEqual(winner["github_user"], "another-user")
        self.assertEqual(winner["vs_js_map"], 16)
        self.readme.write_text(leaderboard.BEGIN_MARKER + leaderboard.END_MARKER, encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "README"):
            self.rebuild("--check")

    def test_winner_groups_and_sweep(self):
        extra = dict(self.rows[2], hash="MultiplyShiftRX")
        set_ns(extra, 0.5)
        self.rows.append(extra)
        self.write()
        for user, browser, dataset, n in (("another", "Chrome iOS (WebKit)", "hologram-31016", 31016),
                                          ("third", "Chromium (V8)", "hologram-31016", 31016),
                                          ("fourth", "Chromium (V8)", "mshtml-37209", 37209)):
            self.env["browser_engine"] = browser
            self.sub.update(github_user=user, browser_engine=browser, dataset_id=dataset, number_of_keys=n)
            for row in self.rows:
                row.update(n=str(n), fixture=dataset)
                if row["tier"] in ("Baseline_JS_Map", "Baseline_WASM_BinarySearch"):
                    row.update(elements=str(n))
                if n == 37209 and row["graph"] == "FastRange":
                    row.update(elements="78208")
            engine = "v8" if "V8" in browser else "webkit"
            self.write(self.run_dir.parents[1] / user / f"20261229-ios-{engine}-045bdaf6")
        snapshots = leaderboard.wasm_snapshots()
        self.assertEqual(len(json.loads(snapshots[self.wasm / "all_runs.json"])), 4)
        leaders = json.loads(snapshots[self.wasm / "leaderboard.json"])
        self.assertEqual({r["github_user"] for r in leaders}, {"another", "third", "fourth"})
        self.assertTrue(all(r["best_hash"] == "MultiplyShiftRX" and r["rawdog_simd128_ns"] == 0.5
                            for r in leaders))

    def test_winning_aot_isa(self):
        self.rows = [r for r in self.rows if r["tier"] != "RawDog_WASM_SIMD128"]
        self.sub["simd128"] = self.env["wasm_simd128"] = False
        for row in self.rows:
            if row["tier"] == "AOT_WASM_SIMD128":
                row["isa"] = "wasm32"
                set_ns(row, 1)
        self.write()
        self.rebuild()
        for name in ("all_runs", "leaderboard"):
            with (self.wasm / f"{name}.csv").open(encoding="utf-8", newline="") as fp:
                csv_row, = csv.DictReader(fp)
            json_row, = json.loads((self.wasm / f"{name}.json").read_bytes())
            for row in (csv_row, json_row):
                self.assertEqual(row["best_tier"], "AOT_WASM_SIMD128")
                self.assertEqual(row["best_isa"], "wasm32")
                self.assertEqual(row["best_latency_isa"], "wasm32")

    def test_case_sensitive_run_order(self):
        self.sub.update(github_user="Zed", github_user_id=456)
        self.write(self.run_dir.parents[1] / "Zed" / self.run_dir.name)
        snapshots = leaderboard.wasm_snapshots()
        runs = json.loads(snapshots[self.wasm / "all_runs.json"])
        self.assertEqual([r["github_user"] for r in runs], ["Zed", "octocat"])

    def test_bad_run_stops_check_and_rebuild(self):
        self.rebuild()
        (self.run_dir / "wasm_environment.json").write_text("{}", encoding="utf-8")
        for args in ((), ("--check",), ("--check-wasm",)):
            with self.subTest(args=args), self.assertRaisesRegex(SystemExit, "invalid WASM"):
                self.rebuild(*args)


class WasmValidationTests(WasmFixture):
    def check(self, valid=True):
        self.write()
        errors = validator.validate_wasm_run_dir(self.run_dir)
        if valid:
            self.assertEqual(errors, [])
        else:
            self.assertTrue(errors)

    def reject_fields(self, obj, fields):
        for key, values in fields.items():
            for value in values:
                with self.subTest(field=key, value=value), patch.dict(obj, {key: value}):
                    self.check(False)

    def test_both_datasets_and_presets(self):
        self.check()
        self.sub["submitted_utc"] = "2026-12-29T18:30:00.1Z"
        self.check()
        del self.sub["chm_table"]
        self.sub.update(dataset_id="mshtml-37209", number_of_keys=37209, preset_id="thorough",
                        submitted_utc="2026-12-29T18:30:00.123+00:00")
        for row in self.rows:
            row.update(fixture="mshtml-37209", n="37209")
            if row["tier"] in ("Baseline_JS_Map", "Baseline_WASM_BinarySearch"):
                row.update(elements="37209")
            if row["graph"] == "FastRange":
                row.update(elements="78208")
        self.env.update(hardware_concurrency=None, ua_model_hint="Phone", webgl_renderer_hint=None,
                        plausibility_flags=["Please check browser engine"])
        self.check()

    def test_compact_pilot_only(self):
        self.sub.update(layout_id="compact_pilot", primary_hash="CompactPilot")
        self.rows = [r for r in self.rows if r["tier"] in validator.WASM_OTHER_TIERS]
        self.check()
        self.reject_fields(self.sub, {"layout_id": ["classic"], "primary_hash": ["MultiplyShiftRX"]})

    def test_discovery_empty_and_incomplete(self):
        def main(*args):
            with patch.object(sys, "argv", ["validate_submission.py", *args]):
                validator.main()

        main("--allow-empty")
        with self.assertRaises(SystemExit):
            main()
        self.write()
        main()
        main(str(self.run_dir))
        (self.root / "scripts").mkdir()
        main(str(self.root / "scripts" / ".." / self.run_dir.relative_to(self.root)))
        (self.run_dir / "submission.json").unlink()
        with self.assertRaises(SystemExit):
            main("--allow-empty")
        stray = self.run_dir.parent / "results.csv"
        stray.touch()
        with self.assertRaises(SystemExit):
            main("--allow-empty")

    def test_path_shape_and_identity(self):
        root = self.root / "data-wasm"
        slug, user, run = self.run_dir.relative_to(root).parts
        self.check()
        for path in (self.root / slug / user / run, self.run_dir.parent, self.run_dir / "extra",
                     root / "x" / user / run, root / ("x" * 49) / user / run, root / "bad--slug" / user / run,
                     root / slug / "-bad" / run, root / slug / ("a" * 40) / run, root / slug / user / "bad.id",
                     root / slug / user / "20261229-android-webkit-045bdaf6",
                     root / slug / user / "20261229-ios-v8-045bdaf6",
                     root / slug / user / "20261228-ios-webkit-045bdaf6",
                     root / slug / user / "20261229-ios-webkit-deadbeef"):
            with self.subTest(path=path):
                self.write(path)
                self.assertTrue(validator.validate_wasm_run_dir(path))
        self.sub.update(platform_slug="ab", github_user="Z")
        self.env.update(platform_slug="ab")
        self.run_dir = root / "ab" / "Z" / run
        self.check()

    def test_file_limits(self):
        self.check()
        for name in validator.WASM_FILES:
            path = self.run_dir / name
            data = path.read_bytes()
            path.unlink()
            self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))
            path.write_bytes(b"\xff")
            self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))
            path.write_bytes(data.ljust(256 * 1024 + 1))
            self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))
            path.write_bytes(data)
        path = self.run_dir / "submission.json"
        path.write_bytes(path.read_bytes().ljust(256 * 1024))
        self.assertEqual(validator.validate_wasm_run_dir(self.run_dir), [])
        (self.run_dir / "extra.html").touch()
        self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))
        (self.run_dir / "extra.html").unlink()
        (self.run_dir / "more").mkdir()
        self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))

    @unittest.skipIf(sys.platform == "win32", "POSIX executable bit and symlink permissions")
    def test_executable_and_links(self):
        self.write()
        file = self.run_dir / "results.csv"
        file.chmod(0o755)
        self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))
        file.chmod(0o644)
        for path in [*self.run_dir.iterdir(), self.run_dir, *list(self.run_dir.parents)[:3]]:
            with self.subTest(path=path):
                target = self.root / "elsewhere"
                path.rename(target)
                path.symlink_to(target)
                self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))
                if target.is_dir():
                    with self.assertRaises(ValueError):
                        validator.discover_wasm_runs(self.root / "data-wasm")
                path.unlink()
                target.rename(path)

    def test_closed_objects(self):
        for obj in (self.sub, self.env):
            self.reject_fields(obj, {"unknown": [{}], "ip": ["192.168.1.1"]})
            for name in set(obj) - {"chm_table"}:
                with self.subTest(name=name), patch.dict(obj):
                    del obj[name]
                    self.check(False)
        for name in ("submission.json", "wasm_environment.json"):
            self.write()
            path = self.run_dir / name
            data = path.read_text(encoding="utf-8")
            for bad in ("[]", "null", "{", '{"os":"iOS",' + data[1:]):
                path.write_text(bad, encoding="utf-8")
                self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))

    def test_submission_values(self):
        self.reject_fields(self.sub, {
            "schema_version": ["1.0.1", 1], "track": ["cpu"], "platform_slug": ["other"],
            "github_user": ["somebody"], "github_user_id": [0, -1, 3.5, True, "1"],
            "submitted_utc": ["2026-02-30T12:00:00Z", "2026-12-29", "2026-12-29T01:00:00-01:00"],
            "perfecthash_commit": ["a" * 39, "B" * 40, "z" * 40],
            "dataset_id": ["custom", "mshtml-37209", []], "number_of_keys": [31016.0, 12],
            "key_bits": [32.0, 64], "layout_id": ["random", {}], "preset_id": ["quick"],
            "primary_hash": ["custom", []], "simd128": [1, False],
            "oracle_verified": [1, False, "true"], "edge_challenge_verified": [1, False],
        })

    def test_environment_values(self):
        self.reject_fields(self.env, {
            "platform_slug": ["another-device"], "device_display": ["other"], "os": ["other"],
            "browser_engine": ["other"], "hardware_concurrency": [True, 0, 1.2],
            "wasm_simd128": [1, False], "cross_origin_isolated": [0, "false"],
            "screen_logical": ["hello", "0x0"], "device_pixel_ratio": [0, True, float("nan"), float("inf")],
            "webgl_renderer_hint": [{}], "ua_model_hint": [1],
            "plausibility_flags": ["oops", [42], [{"dump": 1}]],
        })

    def test_privacy_and_version_numbers(self):
        self.run_dir = self.run_dir.with_name("20261229-ios-browser-045bdaf6")
        for browser in ("Chrome 132.0.6834.83", "Chrome 132.0.1.83", "Chrome 127.0.0.0"):
            self.env["browser_engine"] = self.sub["browser_engine"] = browser
            self.check()
        unsafe = ["x" * 129, "a\x00b", "a\nb", "x\u202eb", "[link](target)", "<img>", "../test",
                  "C:\\Users\\example", "reader@example.invalid", "aa:bb:cc:dd:ee:ff", "=1+2", "  @x",
                  "2001:db8::1", "10.1.2.3", "lan_192.168.1.1", "172.16.0.9", "192.168.1.42", "100.127.0.1", "203.0.113.23"]
        self.reject_fields(self.env, {"ua_model_hint": unsafe, "plausibility_flags": [["10.2.3.4"]]})
        self.reject_fields(self.sub, {"device_category": unsafe})
        self.write()
        path = self.run_dir / "wasm_environment.json"
        for text, escaped in (("10.1.2.3", r"10\u002e1.2.3"),
                              ("reader@example.invalid", r"reader\u0040example.invalid")):
            path.write_text(json.dumps(dict(self.env, ua_model_hint=text)).replace(text, escaped),
                            encoding="utf-8")
            self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))

    def test_csv_structure_and_bounds(self):
        self.write()
        path = self.run_dir / "results.csv"
        data = path.read_text(encoding="utf-8")
        for bad in (data.replace("cpu,os", "os,cpu"), data.replace("cpu,os", "cpu,cpu"),
                    data.replace("cpu,os", "extra,cpu,os"), data.replace("cpu,", ""), data + "missing\n",
                    data.rstrip() + ",extra\n", data + '"unclosed'):
            path.write_text(bad, encoding="utf-8")
            self.assertTrue(validator.validate_wasm_run_dir(self.run_dir))
        rows = self.rows
        for count in (0, 6, 7, 8, 65):
            self.rows = (rows * 6)[:count]
            self.check(count == 8)
        self.rows = rows + [rows[0]]
        self.check(False)
        self.rows = [dict(r, contract="throughput") for r in rows]
        self.check(False)

    def test_result_types_and_statistics(self):
        self.reject_fields(self.rows[0], {
            "fixture": ["custom"], "n": ["37209", "31016.0"], "samples": ["6", "7.0"], "queries": ["255"],
            "width": ["0"], "elements": ["-1"], "bits": ["x"], "contract": ["other"], "tier": ["RawDog"],
            "min_ns_per_key": ["2.8"], "q1_ns_per_key": ["2", "4"], "q3_ns_per_key": ["2.99"],
            "gkeys_per_s": ["0.35"],
        })
        self.reject_fields(self.rows[2], {"contract": ["latency"], "hash": ["bogus"]})
        for key in validator.RESULT_COLUMNS[-5:]:
            self.reject_fields(self.rows[0], {key: ["NaN", "-Inf", "1e999", "-1", "0", ""]})
        self.rows[0].update(q3_ns_per_key="2.999", gkeys_per_s="0.348")
        self.check()

    def test_tier_and_device_consistency(self):
        self.reject_fields(self.rows[0], {"cpu": ["Other device"], "os": ["Windows"], "bits": ["32"],
                                         "graph": ["BipartitePow2"], "width": ["4"], "isa": ["JS"]})
        js = next(r for r in self.rows if r["tier"] == "Baseline_JS_Map")
        self.reject_fields(js, {"tier": ["CompactPilot_WASM", "Baseline_WASM_FlatHash"]})
        self.sub["simd128"] = self.env["wasm_simd128"] = False
        self.rows = [r for r in self.rows if r["tier"] != "RawDog_WASM_SIMD128"]
        self.check(False)
        for row in self.rows:
            if row["tier"] == "AOT_WASM_SIMD128":
                row["isa"] = "wasm32"
        self.check()

    def test_geometry_without_primary_table(self):
        self.reject_fields(self.rows[0], {"elements": ["62031", "500000", "65536"]})
        self.rows.append(dict(self.rows[2], hash="MultiplyShiftRX", elements="31016"))
        self.check(False)
        self.rows.pop()
        self.sub["layout_id"] = "classic"
        for row in self.rows:
            if row["graph"] == "FastRange":
                row.update(graph="ClassicPow2", elements="65536")
        self.check()
        self.reject_fields(self.rows[0], {"elements": ["65535", "32768"]})

    def test_physics_floors_and_ceiling(self):
        for row, floor in ((self.rows[0], 0.20), (self.rows[1], 0.55), (self.rows[-1], 2.50)):
            for ns in (floor - 0.001, floor, 50000, 50000.01):
                with self.subTest(tier=row["tier"], ns=ns), patch.dict(row):
                    set_ns(row, ns)
                    self.check(floor <= ns <= 50000)

    def test_seed_validation_from_files(self):
        table = dict(hash_name="XorShiftMultiplyRX", seeds=[0xfd41fd13, 0x603a7e63, 0x0f0c19, 0, 0],
                     bank1_elements=64, bank2_elements=64, number_of_table_elements=128, bits_per_key=33.57)
        self.sub.update(chm_table=table, number_of_keys=61)
        for row in self.rows:
            row["n"] = "61"
            if row["tier"] in ("Baseline_JS_Map", "Baseline_WASM_BinarySearch"):
                row["elements"] = "61"
            if row["hash"] == table["hash_name"]:
                row["elements"] = "128"
        keys = tuple(i * 0x9e3779b9 & 0xffffffff for i in range(1, 62))
        with (patch.dict(validator.WASM_DATASETS, {"hologram-31016": (61, "", "")}),
              patch.object(validator, "wasm_keys", return_value=keys) as load):
            self.check()
            load.assert_called_once_with("hologram-31016")
            with patch.dict(self.rows[0], elements="129"):
                self.check(False)
            with patch.dict(table, bits_per_key=32):
                self.check(False)
            with patch.object(self, "rows", [dict(r, hash="MultiplyShiftRX") if r["graph"] == "FastRange" else r
                                             for r in self.rows]):
                self.check(False)
            self.reject_fields(table, {
                "hash_name": ["MultiplyShiftRX", "unknown"], "extra": [1], "bank1_elements": [True, -1],
                "number_of_table_elements": [128.0, 129], "bank2_elements": [0, 64.0],
                "seeds": [[0] * 4, [0] * 6, [0] * 5, [True] * 5, [2**32] * 5, [-1] * 5, "12345"],
                "bits_per_key": [7.99, 256.01, "32", float("nan")],
            })

    def test_shared_download_failure_stops_validation(self):
        self.sub["chm_table"] = dict(hash_name="XorShiftMultiplyRX", seeds=[0xce53fecf, 0xde15eab5, 0xc1d17, 0, 0],
                                     bank1_elements=32576, bank2_elements=32576,
                                     number_of_table_elements=65152, bits_per_key=33.61)
        self.write()
        self.sub.update(github_user="another", github_user_id=456)
        self.write(self.run_dir.parents[1] / "another" / self.run_dir.name)
        validator.wasm_keys.cache_clear()
        with (patch.object(sys, "argv", ["validate_submission.py", "--allow-empty"]),
              patch.object(validator, "urlopen", side_effect=TimeoutError) as fetch,
              self.assertRaises(SystemExit)):
            validator.main()
        fetch.assert_called_once()

    def test_key_sources_and_fetch_failures(self):
        raw = bytes.fromhex("04030201")
        fixture = (1, "keys/example.keys", hashlib.sha256(raw).hexdigest())
        validator.wasm_keys.cache_clear()
        self.addCleanup(validator.wasm_keys.cache_clear)
        with patch.dict(validator.WASM_DATASETS, example=fixture), patch.object(validator, "urlopen") as fetch:
            for bad in (b"", raw[:-1], bytes(4), raw + b"extra"):
                fetch.return_value = io.BytesIO(bad)
                with self.assertRaisesRegex(ValueError, "key file"):
                    validator.wasm_keys("example")
            fetch.side_effect = IncompleteRead(b"")
            with self.assertRaisesRegex(ValueError, "cannot download"):
                validator.wasm_keys("example")
            fetch.side_effect = None
            fetch.return_value = io.BytesIO(raw)
            self.assertEqual(validator.wasm_keys("example"), (0x01020304,))
            validator.wasm_keys.cache_clear()
            fetch.reset_mock()
            (self.root / "harness").mkdir()
            (self.root / "harness/example.keys").write_bytes(raw)
            self.assertEqual(validator.wasm_keys("example"), (0x01020304,))
            fetch.assert_not_called()

    def test_canonical_key_digest_is_required(self):
        validator.wasm_keys.cache_clear()
        self.addCleanup(validator.wasm_keys.cache_clear)
        for dataset, (n, path, _) in validator.WASM_DATASETS.items():
            local = self.root / ".cache/perfecthash-src" / path
            local.parent.mkdir(parents=True)
            local.write_bytes(bytes(n * 4))
            with self.assertRaisesRegex(ValueError, "key file"):
                validator.wasm_keys(dataset)


class ChmSeedTests(unittest.TestCase):
    def test_chm_bijection(self):
        # PhWasmBuildChm01FromSeedsEx + PhWasmVerifyTable accept each vector
        # on these 61 keys and reject each single-bit mutation below.
        keys = tuple(i * 0x9e3779b9 & 0xffffffff for i in range(1, 62))
        vectors = {
            "MultiplyShiftR": (0x457e319f, 0x0eb9c49b, 0x061c00, 0, 0),
            "MultiplyShiftRX": (0xe73d9a99, 0x14fc909d, 0x111400, 0, 0),
            "Mulshrolate2RX": (0x0f8b0e91, 0x4d32ccd5, 0x130b00, 0, 0),
            "Mulshrolate4RX": (0xefabeea3, 0x424db025, 0x1b1900, 0x1718501f, 0x4eedda0b),
            "XorShiftMultiplyRX": (0xfd41fd13, 0x603a7e63, 0x0f0c00, 0, 0),
            "MultiplyXorShiftMultiplyRX": (0xd9f27ba5, 0x27f95ae1, 0x0c1c00, 0x12373c7f, 0xf94c3799),
        }
        for layout, left, right, shift in (
            ("classic", 128, 0, 25), ("bipartite", 64, 64, 26),
            ("fastrange", 64, 64, 25), ("fastrange_skew", 96, 64, 25),
        ):
            for name, vector in vectors.items():
                with self.subTest(layout=layout, name=name):
                    seeds = list(vector)
                    seeds[2] |= shift
                    table = dict(hash_name=name, seeds=seeds, bank1_elements=left,
                                 bank2_elements=right, number_of_table_elements=left + right)
                    validator.verify_wasm_chm(table, layout, keys)
                    seeds[0] ^= 1
                    with self.assertRaises(ValueError):
                        validator.verify_wasm_chm(table, layout, keys)

    def test_chm_invalid_geometry(self):
        for layout, left, right, total, shift in (
            ("classic", 128, 0, 128, 24),    # Would address 256 vertices.
            ("classic", 128, 0, 129, 25),
            ("classic", 128, 1, 129, 25),
            ("classic", 127, 0, 127, 25),
            ("bipartite", 64, 65, 129, 26),
            ("fastrange", 60, 64, 124, 25),
            ("fastrange", 2**31, 2**31, 2**32, 25),
        ):
            with self.subTest(layout=layout, left=left, right=right):
                table = dict(hash_name="MultiplyShiftRX", seeds=[3, 5, shift, 0, 0],
                             bank1_elements=left, bank2_elements=right,
                             number_of_table_elements=total)
                with self.assertRaisesRegex(ValueError, "bank|table size|layout"):
                    validator.verify_wasm_chm(table, layout, tuple(range(1, 62)))
