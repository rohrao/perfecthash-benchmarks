#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate benchmark submission directories for schema, toolchain/flag provenance, oracle parity, and zero PII."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from functools import cache
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from urllib.request import urlopen

from benchmark_paths import MOUNT_ROOT, PROFILE_ROOT, REDACTED
from cache_topology import LINUX_CACHE_SCOPE, WINDOWS_CACHE_SCOPE
from linux_cpu import linux_summary
from memory_info import MAX_MEMORY_BYTES, MAX_MODULES, MEMORY_TYPES, SPEED_RANGE
from neon_dispatch import can_report_dispatch
from raw_measurements import raw_measurements
from windows_cpu import windows_affinity, windows_summary

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "harness/manifest/manifest.json"
SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
GH_USER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
RUN_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9_]+)*$")

PRE_ABI3_SHA = "3f1f749b959538c39dbe1c580849f0e8a4fcb695e0a10f430677879331c32840"
PRE_ABI3_COMMIT = "ca03b8ccd5edf35497c3cecf240fe3545202e1de"
LEGACY_COMMIT = "7481eea259da69a99d1c79136a0c17fc491a28fa"
LEGACY_MANIFEST_SHAS = {
    "1bcdaa36333f18030066b1d42563ec35312bfe5fc09238e5c34c66160b34f80f",
}
RESULT_COLUMNS = (
    "cpu", "os", "fixture", "n", "graph", "bits", "hash", "elements",
    "contract", "tier", "width", "isa", "samples", "queries",
    "ns_per_key", "q1_ns_per_key", "q3_ns_per_key", "min_ns_per_key", "gkeys_per_s",
)
REQUIRED_RESULT_COLS = set(RESULT_COLUMNS)

AOT_UNITS = {
    "AOT_C_Shared": "C",
    "AOT_Rust_Inline": "Rust",
    "AOT_CPP_Native_Scalar": "Native",
    "AOT_CPP_Native_Batch": "Native",
    "AOT_CPP_Native_ScalarStore": "ScalarStore",
    "AOT_CPP_Portable_Scalar": "Portable",
    "AOT_CPP_Portable_Batch": "Portable",
}

DRIVER_TIERS = {
    "aot.jsonl": set(AOT_UNITS),
    "online.jsonl": {
        "C_Portable_Scalar", "C_Portable_BatchPrefetch", "RawDog_Scalar_API",
        "RawDog_Emitted_Scalar_Batch", "RawDog_SIMD", "LLVM_MCJIT_Scalar", "LLVM_MCJIT_Batch",
    },
    "extra.jsonl": {"HashKeys", "CompactPilot_C_Prefetch", "CompactPilot_RawDog"},
}

PII_PATTERNS = [
    (re.compile(PROFILE_ROOT + r'(?![\\/]|<user>(?:[\\/"]|$))', re.I), "unsanitized user profile path"),
    (re.compile(MOUNT_ROOT, re.I), "local mount path"),
    (re.compile(r"\b(?:private cpu|preprod|colossus)\b", re.I), "restricted internal identifier"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "email address in data payload"),
]


def scan_text_for_pii(path: Path, errors: list[str]) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    # Check strings after decoding JSON escapes, including escaped path
    # separators. Keep the raw scan for malformed files and non-JSON data.
    if path.suffix in (".json", ".jsonl") and "\\" in text:
        decoded = []
        for record in (text.splitlines() if path.suffix == ".jsonl" else [text]):
            try:
                # Retain duplicate names so a later entry cannot hide a path.
                value = json.loads(record, object_pairs_hook=list)
            except ValueError:
                continue
            decoded.append(json.dumps(value, ensure_ascii=False))
        text += "\n" + "\n".join(decoded)
    for regex, reason in PII_PATTERNS:
        if regex.search(text):
            errors.append(f"{path.relative_to(ROOT)}: found {reason}")


def check_dispatch(row: dict, case: dict, where: str) -> None:
    """Match successful vector claims to the native driver's dispatch evidence."""
    tier = row["tier"]
    isa, width = row.get("isa"), row.get("width")
    if tier in AOT_UNITS:
        unit = AOT_UNITS[tier]
        vector = False if unit in ("C", "ScalarStore") else None
        if (width != 1 or isa != ("portable" if unit == "Portable" else "native")
                or row["is_vector"] is not vector):
            raise ValueError(f"{where} invalid AOT dispatch evidence")
    elif tier.startswith("C_Portable_"):
        if (width != 1 or isa != "scalar" or row.get("is_vector") is not False
                or row.get("jit_state") != 0 or row.get("lanes") != 0):
            raise ValueError(f"{where} invalid portable dispatch evidence")
    elif tier == "HashKeys":
        widths = {"Scalar": 1, "NEON": 4, "AVX2": 8, "AVX-512": 16}
        bits = 16 if case["bits"] == 16 and case["elements"] <= 65_536 else 32
        if (isa not in widths or width != widths[isa] or row.get("is_vector") is not (width != 1)
                or row.get("vertex_bits") != bits):
            raise ValueError(f"{where} inconsistent HashKeys dispatch evidence")
    elif tier == "CompactPilot_C_Prefetch":
        if isa != "Scalar" or width != 1 or row.get("is_vector") is not False:
            raise ValueError(f"{where} invalid scalar pilot measurement")
    elif tier == "CompactPilot_RawDog":
        if (isa not in ("AVX2", "AVX-512", "NEON-staging", "SVE2") or width != 16
                or row.get("is_vector") is not (isa != "NEON-staging")):
            raise ValueError(f"{where} invalid pilot dispatch evidence")
    elif tier == "RawDog_SIMD":
        # A wider logical batch can consist of multiple native vectors.
        lanes = {"NEON": 4, "AVX128": 4, "AVX2": 8, "AVX512": 16}
        if (width not in (4, 8, 16) or row.get("jit_state") != 31 or row.get("is_vector") is not True
                or isa not in lanes or row.get("lanes") != lanes[isa] or lanes[isa] > width):
            raise ValueError(f"{where} inconsistent RawDog SIMD dispatch evidence")
    elif tier in ("RawDog_Scalar_API", "RawDog_Emitted_Scalar_Batch"):
        if (isa != "scalar" or width != 1 or row.get("is_vector") is not False
                or row.get("jit_state") != 9 or row.get("lanes") != 0):
            raise ValueError(f"{where} invalid scalar RawDog binding")
    elif tier.startswith("LLVM_MCJIT_"):
        state = row.get("jit_state")
        scalar = tier == "LLVM_MCJIT_Scalar"
        if (type(state) is not int or not state & 1 or state & ~15 or row.get("lanes") != 0
                or (scalar and state & 6) or row.get("is_vector") is not bool(state & 2)
                or isa != ("scalar" if scalar else "LLVM")
                or width not in ((1,) if scalar else (4, 8, 16))):
            raise ValueError(f"{where} invalid LLVM binding")


def validate_raw_measurements(raw_dir: Path, manifest: list[dict], current: bool, lookup_only: bool,
                              units: dict, llvm: bool, arch: str) -> set[str]:
    """Check driver records before normalization can replace fixture fields."""
    by_id = {f["id"]: f for f in manifest}
    by_case = {(f["fixture"], f["graph"], f["bits"], f["hash"]): f for f in manifest}
    sizes = {f["fixture"]: f["n"] for f in manifest}
    sizes.update({"Uniform32_1000000": 1_000_000, "Uniform32_10000000": 10_000_000})
    protocols = set()
    seen = set()
    emitted = set()
    scalar_builds = {}
    for name, where, row in raw_measurements(raw_dir):
        if "neon_rawdog_calls" in row and (not current or name != "extra.jsonl" or row.get("status") != "ok"):
            raise ValueError(f"{where} unexpected neon_rawdog_calls")
        if "windows_samples" in row or "windows_qos" in row:
            protocols.add("windows_cpu")
        if "linux_samples" in row:
            protocols.add("linux_cpu")
        if not (current or "windows_samples" in row or "linux_samples" in row):
            continue

        tier = row.get("tier")
        if tier not in DRIVER_TIERS[name]:
            raise ValueError(f"{where} unexpected measurement tier")
        if current and lookup_only and name != "aot.jsonl" and tier != "CompactPilot_C_Prefetch":
            raise ValueError(f"{where} unexpected measurement in lookup-only capture")
        supported = row.get("status") == "ok"
        if not supported and row.get("status") != "unsupported":
            raise ValueError(f"{where} invalid measurement status")
        if current:
            if type(row.get("width")) is not int:
                raise ValueError(f"{where} invalid measurement width")
            isa = row.get("isa")
            if ((isa in ("NEON", "NEON-staging", "SVE2") and arch not in ("arm64", "aarch64"))
                    or (isa in ("AVX128", "AVX2", "AVX512", "AVX-512") and arch not in ("x86_64", "amd64"))):
                raise ValueError(f"{where} {isa} incompatible with {arch}")
            # Only a driver that compiled code can report its cost.
            compilation = {k for k in row if k.startswith("compile_")}
            expected = set()
            if supported and name == "aot.jsonl":
                expected = {"compile_unit", "compile_unit_us"}
            elif supported and tier.startswith(("RawDog_", "LLVM_MCJIT_")):
                expected = {"compile_warm_us", "compile_cold_us", "compile_samples_us"}
            elif supported and tier == "CompactPilot_RawDog" and compilation:
                expected = {"compile_warm_us", "compile_cold_us"}
            if compilation != expected:
                raise ValueError(f"{where} inconsistent compilation fields")
            for field in compilation - {"compile_unit", "compile_samples_us"}:
                value = row[field]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{where} invalid {field}")
            if (("rc" in row) != (not supported and name == "online.jsonl")
                    or ("reason" in row) != (not supported and tier == "CompactPilot_RawDog")):
                raise ValueError(f"{where} inconsistent status fields")
        if not supported:
            if any(k in row for k in ("samples_ns", "windows_samples", "linux_samples", "queries")):
                raise ValueError(f"{where} invalid measurement status")
            if tier == "CompactPilot_RawDog":
                if (row.get("reason") != "PH_E_NOT_IMPLEMENTED" or row.get("width") != 16
                        or row.get("isa") not in ("AVX2", "AVX-512", "NEON-staging", "SVE2")
                        or row.get("is_vector") is not None):
                    raise ValueError(f"{where} invalid unsupported pilot record")
            elif (tier not in ("RawDog_SIMD", "RawDog_Scalar_API", "LLVM_MCJIT_Scalar", "LLVM_MCJIT_Batch")
                  or row.get("rc") != "0xE0040230"  # PH_E_NOT_IMPLEMENTED
                  or row.get("jit_state") != 0 or row.get("lanes") != 0 or row.get("is_vector") is not False
                  or row.get("isa") != ("scalar" if row.get("width") == 1 else "auto")):
                raise ValueError(f"{where} invalid unsupported record")

        if name == "extra.jsonl":
            if "id" in row:
                raise ValueError(f"{where} extra driver does not emit fixture IDs")
            if tier == "HashKeys":
                case = by_case[row["fixture"], row["graph"], row["bits"], row["hash"]]
                if "elements" in row and row["elements"] != case["elements"]:
                    raise ValueError(f"{where} conflicting table size")
                check_dispatch(row, case, where)
                key = (tier, case["id"], row["isa"])
                n = case["n"]
            elif row["hash"] == row["graph"] == "CompactPilot" and row["bits"] == 8:
                if supported:
                    check_dispatch(row, {}, where)
                n = sizes[row["fixture"]]
                key = (tier, row["fixture"], row["isa"])
            else:
                raise ValueError(f"{where} unexpected extra driver identity")
            if row["n"] != n:
                raise ValueError(f"{where} does not match a canonical fixture size")
            passes = (500_000 + n - 1) // n
        else:
            case = by_id[row["id"]]
            identity = ("n", "fixture", "hash", "graph", "bits", "elements")
            if any(row[k] != case[k] for k in identity if k in row):
                raise ValueError(f"{where} measurement does not match fixture")
            if supported:
                check_dispatch(row, case, where)
            if current and name == "aot.jsonl":
                unit = AOT_UNITS[tier]
                if (row.get("compile_unit") != unit or unit not in units
                        or row["compile_unit_us"] != units[unit]["compile_unit_us"]):
                    raise ValueError(f"{where} inconsistent AOT compilation unit")
            if current and supported and tier.startswith(("RawDog_", "LLVM_MCJIT_")):
                builds = row.get("compile_samples_us")
                if (not isinstance(builds, list) or len(builds) != 4
                        or any(type(t) not in (float, int) or not math.isfinite(t) or t < 0 for t in builds)
                        or row.get("compile_cold_us") != builds[0]
                        or row.get("compile_warm_us") != sorted(builds[1:])[1]):
                    raise ValueError(f"{where} inconsistent JIT compilation samples")
                # Both measurements reuse the same scalar compilation.
                if tier in ("RawDog_Scalar_API", "RawDog_Emitted_Scalar_Batch"):
                    if scalar_builds.setdefault(case["id"], builds) != builds:
                        raise ValueError(f"{where} conflicting scalar JIT compilation samples")
            key = (tier, case["id"], row.get("width", 1))
            if tier == "RawDog_Scalar_API" and supported:
                emitted.add(("RawDog_Emitted_Scalar_Batch", case["id"], 1))
            n, passes = case["n"], 8
        if key in seen:
            raise ValueError(f"{where} duplicate measurement {key}")
        seen.add(key)
        if not supported:
            continue
        timings = row.get("samples_ns")
        if (not isinstance(timings, list) or len(timings) != 9 or
                any(type(t) is not int or t <= 0 for t in timings)):
            raise ValueError(f"{where} expected 9 positive timing samples")
        if type(row.get("queries")) is not int or row["queries"] != passes * n:
            raise ValueError(f"{where} expected {passes * n} queries per sample")

    if current:
        # Unsupported JIT combinations still have a record. The emitted
        # scalar batch only runs if scalar compilation succeeded.
        tiers = {tier for tier, unit in AOT_UNITS.items() if unit in units}
        required = {(tier, ident, 1) for tier in tiers for ident in by_id}
        required.update(("CompactPilot_C_Prefetch", fixture, "Scalar") for fixture in sizes)
        if not lookup_only:
            required.update(emitted)
            for ident in by_id:
                required.add(("HashKeys", ident, "Scalar"))
                for tier in ("C_Portable_Scalar", "C_Portable_BatchPrefetch", "RawDog_Scalar_API"):
                    required.add((tier, ident, 1))
                for width in (4, 8, 16):
                    required.add(("RawDog_SIMD", ident, width))
                    if llvm:
                        required.add(("LLVM_MCJIT_Batch", ident, width))
                if llvm:
                    required.add(("LLVM_MCJIT_Scalar", ident, 1))
            # Each enabled ISA runs on both fixture sets except pilot-only SVE2.
            isas = {isa for t, _, isa in seen if t in ("HashKeys", "CompactPilot_RawDog")}
            if "AVX-512" in isas:
                isas.add("AVX2")  # HasAvx(TRUE) also requires AVX2.
            for isa in isas - {"Scalar"}:
                if isa != "SVE2":
                    required.update(("HashKeys", f, "NEON" if isa == "NEON-staging" else isa) for f in by_id)
                required.update(("CompactPilot_RawDog", f, "NEON-staging" if isa == "NEON" else isa) for f in sizes)
        if seen != required:
            raise ValueError(f"missing or unexpected measurements, e.g. {sorted(required ^ seen)[0]}")
    return protocols


def validate_cpu_results(raw_dir: Path, sub: dict, hw: dict, toolchain: dict, rows: list[dict]) -> None:
    """Check the requested policy, observed endpoints and published results together."""
    invocations = toolchain["benchmark_invocations"]
    argv = invocations.get("runner_argv", [])
    if not isinstance(argv, list) or any(not isinstance(arg, str) for arg in argv):
        raise ValueError("runner_argv must be an array of strings")
    if sub.get("schema_version") == 2 and (not argv or not argv[0].strip() or argv[0].startswith("-")):
        raise ValueError("runner_argv must include the benchmark runner")
    flags = argparse.ArgumentParser(add_help=False, exit_on_error=False, allow_abbrev=False)
    flags.add_argument("--pin-cpu")
    flags.add_argument("--aot-cpu", default="native")
    flags.add_argument("--lookup-only", action="store_true")
    flags.add_argument("--no-rust", action="store_true")
    flags.add_argument("--windows-qos", choices=("high", "default"))
    flags.add_argument("--windows-min-mhz", type=int)
    args, _ = flags.parse_known_args(argv)
    current = sub.get("schema_version") == 2
    # Older captures include eight more cases and a different FastRange
    # geometry. Use their original identities only for validating raw rows.
    if sub.get("manifest_sha256") in (PRE_ABI3_SHA, *LEGACY_MANIFEST_SHAS):
        manifest = json.loads(MANIFEST.with_name("historical-identities.json").read_bytes())
    else:
        manifest = json.loads(MANIFEST.read_bytes())
    # An ID is meaningful only within its manifest. This also checks old
    # results that predate raw timing telemetry.
    by_id = {case["id"]: case for case in manifest}
    recorded = "neon_dispatch_protocol" in sub or "neon_dispatch_protocol" in toolchain
    if recorded and (not current or args.lookup_only or sub.get("arch") not in ("arm64", "aarch64")
                     or not can_report_dispatch(sub, toolchain)):
        raise ValueError("NEON dispatch inconsistent with recorded benchmark runner")
    for row in rows:
        neon = row["tier"] == "HashKeys" and row["isa"] == "NEON"
        if neon and (recorded or "neon_dispatch" in row):
            if not recorded or row.get("neon_dispatch") not in ("static", "rawdog", "mixed"):
                raise ValueError("invalid or missing NEON dispatch evidence")
        elif row.get("neon_dispatch", "") != "":
            raise ValueError("unexpected NEON dispatch in results.csv")
        if row["graph"] == "CompactPilot":
            continue
        case = by_id.get(row["id"])
        if case is None or any(row[k] != str(case[k]) for k in
                               ("fixture", "n", "graph", "bits", "hash", "elements")):
            raise ValueError("results.csv case identity does not match the submission manifest")
    units = toolchain["aot_compilations"]
    rust = "Rust" in units
    llvm = "online_llvm_stage_cmd" in invocations
    if current:
        if not sub.get("arch") or hw.get("arch") != sub["arch"]:
            raise ValueError("inconsistent capture architecture")
        if not sub.get("cpu_display") or sub["cpu_display"] != hw.get("cpu_model"):
            raise ValueError("inconsistent CPU model")
        pinned = sub["os"] in ("Linux", "WSL2") and sub["affinity"] != "default"
        prefix = ["taskset", "-c", sub["affinity"]] if pinned else []
        if invocations.get("cpu_pinning_prefix") != prefix:
            raise ValueError("inconsistent CPU pinning prefix")
        stages = {"aot_stage_cmd": 5, "extra_stage_cmd": 3}
        if not args.lookup_only:
            stages["online_rawdog_stage_cmd"] = 5
        if llvm:
            stages["online_llvm_stage_cmd"] = 5
        for key, count in stages.items():
            command = invocations.get(key)
            if (not isinstance(command, list) or len(command) != len(prefix) + count
                    or command[:len(prefix)] != prefix or not all(isinstance(a, str) and a for a in command)):
                raise ValueError(f"inconsistent benchmark driver commands for {key}")
        mode = "lookup" if args.lookup_only else "bench"
        online = ["<fixtures>", "0", str(len(manifest) - 1)]
        aot_args = [a.replace("\\", "/") for a in invocations["aot_stage_cmd"][-4:]]
        if (aot_args != ["-B", "<harness>/aot/run.py", "<fixtures>", "<aot_build>"]
                or invocations["extra_stage_cmd"][-2:] != [mode, "<fixtures>"]
                or ("online_rawdog_stage_cmd" in invocations) == args.lookup_only
                or (not args.lookup_only and invocations["online_rawdog_stage_cmd"][-4:] != online + ["raw"])
                or (llvm and invocations["online_llvm_stage_cmd"][-4:] != online + ["llvm"])):
            raise ValueError("inconsistent benchmark driver commands")
        if ((rust and args.no_rust) or (llvm and args.lookup_only)
                or sub.get("llvm_mcjit_enabled") is not llvm
                or toolchain["compilers_and_tools"].get("llvm_mcjit_enabled") is not llvm):
            raise ValueError("inconsistent optional benchmark configuration")
        build = raw_dir / "aot-build.json"
        if not build.is_file():
            raise ValueError("missing raw/aot-build.json")
        aot = json.loads(build.read_bytes())
        if (not isinstance(aot, dict) or aot.get("units") != units
                or aot.get("arch", "").lower() != sub["arch"] or aot.get("cpu") != args.aot_cpu
                or aot.get("cases") != [f["id"] for f in manifest]
                or set(units) - {"Rust"} != set(AOT_UNITS.values()) - {"Rust"}
                or aot.get("manifest_sha256") != sub["manifest_sha256"]):
            raise ValueError("inconsistent AOT build metadata")
        for unit, metadata in units.items():
            field = {"C": "c_compiler", "Rust": "rust_compiler"}.get(unit, "cxx_compiler")
            compiler = metadata.get("compiler")
            if (not isinstance(compiler, str) or not compiler.strip() or compiler.strip() == REDACTED
                    or compiler != toolchain["compilers_and_tools"].get(field)
                    or (unit in ("Native", "Rust") and compiler != sub.get(field))):
                raise ValueError(f"inconsistent compiler identity for {unit}")
            command = metadata.get("cmd")
            if (not isinstance(command, list) or len(command) < 4 or command[-2] != "-o"
                    or not all(isinstance(arg, str) and arg.strip() for arg in command)):
                raise ValueError(f"missing compiler command for {unit}")
            command = [arg.replace("\\", "/") for arg in command]
            source = {"C": "<harness_aot>/lookup.c", "Rust": "<tmp>/inline.rs"}.get(
                unit, "<harness_aot>/driver.cpp")
            if (source not in command[1:-2] or not metadata.get("file")
                    or command[-1] != f"<aot_build>/{metadata['file']}"
                    or ("-DAOT_PORTABLE" in command) != (unit == "Portable")
                    or ("-DAOT_SCALAR_STORE" in command) != (unit == "ScalarStore")):
                raise ValueError(f"inconsistent compiler command for {unit}")
            if unit == "Rust":
                verbose = metadata.get("verbose")
                if (not isinstance(verbose, str) or not verbose or verbose.splitlines()[0] != compiler
                        or verbose != toolchain["compilers_and_tools"].get("rust_verbose")):
                    raise ValueError("inconsistent verbose Rust compiler identity")
    protocols = validate_raw_measurements(raw_dir, manifest, current, args.lookup_only, units, llvm, sub.get("arch"))
    protocols.update(key for key in ("windows_cpu", "linux_cpu") if key in invocations)
    os_name = sub.get("os")
    # Older Windows runners ignored the Linux-only numeric --pin-cpu and
    # recorded default affinity. Group syntax and applied Windows pins are new.
    windows_pin = os_name == "Windows" and (
        ":" in (args.pin_cpu or "") or sub.get("affinity", "default") != "default"
        or invocations.get("affinity", "default") != "default"
    )
    if args.windows_qos or args.windows_min_mhz is not None or windows_pin:
        protocols.add("windows_cpu")
    if not protocols and not current:
        # Legacy runs predate the summaries. Linux already accepted --pin-cpu.
        return

    expected = {"Linux": "linux_cpu", "WSL2": "linux_cpu", "Windows": "windows_cpu"}.get(os_name)
    if expected is None and os_name != "macOS":
        raise ValueError("unknown measurement platform")
    if protocols != ({expected} if expected else set()) or hw.get("os") != os_name:
        raise ValueError("CPU telemetry does not match the submission platform")
    summary = invocations.get(expected)
    if expected and not isinstance(summary, dict):
        raise ValueError(f"missing or invalid {expected} summary")
    affinity = sub["affinity"]
    if os_name == "macOS" and (affinity != "default" or args.pin_cpu is not None):
        raise ValueError("unsupported macOS affinity")
    if affinity != invocations["affinity"] or any(r["affinity"] != affinity for r in rows):
        raise ValueError("inconsistent CPU affinity labels")
    actual = None
    if expected == "windows_cpu":
        if windows_affinity(args.pin_cpu) != affinity:
            raise ValueError("Windows affinity differs from --pin-cpu")
        actual = windows_summary(raw_dir, affinity, args.windows_qos or "high", args.windows_min_mhz)
    elif expected == "linux_cpu":
        if args.pin_cpu is not None and (not re.fullmatch(r"[0-9]+", args.pin_cpu)
                                         or str(int(args.pin_cpu)) != affinity):
            raise ValueError("Linux affinity differs from --pin-cpu")
        actual = linux_summary(raw_dir, affinity)
    if actual is not None and (actual != summary or actual["rows"] != len(rows)):
        raise ValueError(f"{expected} summary or timing count differs from raw data")

    # Use exactly the runner's fixture mapping, quantiles, rounding and CSV
    # representation. A multiset permits reordered rows and retains duplicates.
    from run_benchmark import RESULT_COLS, assemble_results

    normalized = assemble_results(raw_dir, manifest, sub["cpu_display"], os_name, affinity)
    # Archived CSVs predate neon_dispatch. New counts still require a matching label.
    observed = Counter(tuple(row.get(key, "") if key == "neon_dispatch" else row[key] for key in RESULT_COLS)
                       for row in rows)
    derived = Counter(tuple("" if row[key] is None else str(row[key]) for key in RESULT_COLS)
                      for row in normalized)
    if observed != derived:
        raise ValueError("results.csv benchmark identities, counts or timings differ from raw data")
    if current and sub.get("measured_rows") != len(rows):
        raise ValueError("measured_rows differs from results.csv")


def hardware_object(pairs: list[tuple]) -> dict:
    # Reject shadowed values before a duplicate name can hide private data.
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate hardware field")
    return obj


def validate_hardware(hw: dict, affinity: str) -> None:
    """Accept historical captures and only aggregate RAM and cache fields."""
    slices = ("l3_min_slice_bytes", "l3_max_slice_bytes", "l3_total_bytes")
    limits = {
        "memory_total_bytes": (1, MAX_MEMORY_BYTES),
        "memory_populated_dimms": (1, MAX_MODULES),
        "memory_configured_speed_mts": SPEED_RANGE,
        "memory_rated_speed_mts": SPEED_RANGE,
        **{key: (1, 1 << 40) for key in (*slices, "l1d_cache_bytes", "l2_cache_bytes", "l3_cache_bytes")},
    }
    allowed = {
        "platform_slug", "cpu_model", "os", "arch", "logical_cpus", "physical_cpus",
        "performance_cores", "efficiency_cores", "page_size_bytes", "max_clock_mhz",
        "microarchitecture", "governor", "scaling_max_mhz", "energy_performance_preference",
        "memory_type", "asymmetric_l3", "cache_scope", *limits,
    }
    if hw.keys() - allowed or any(isinstance(value, (list, dict)) for value in hw.values()):
        raise ValueError("unexpected hardware field (only aggregate hardware details are allowed)")
    for key, (low, high) in limits.items():
        if key in hw and (type(hw[key]) is not int or not low <= hw[key] <= high):
            raise ValueError(f"{key} must be an integer in {low}..{high}")
    if "memory_type" in hw and hw["memory_type"] not in MEMORY_TYPES:
        raise ValueError("invalid memory_type")
    if hw.get("memory_rated_speed_mts", SPEED_RANGE[1]) < hw.get("memory_configured_speed_mts", 0):
        raise ValueError("memory_rated_speed_mts below configured speed")

    pinned = affinity != "default"
    if "cache_scope" in hw:
        os_name = hw.get("os")
        scope = {"Windows": WINDOWS_CACHE_SCOPE, "Linux": LINUX_CACHE_SCOPE, "WSL2": LINUX_CACHE_SCOPE}
        if not pinned or os_name not in scope or hw["cache_scope"] != scope[os_name]:
            raise ValueError("invalid cache_scope for platform or affinity")
    if type(hw.get("asymmetric_l3", False)) is not bool:
        raise ValueError("asymmetric_l3 must be a boolean")
    if hw.get("asymmetric_l3"):
        if not all(key in hw for key in slices):
            raise ValueError("asymmetric_l3 requires minimum, maximum and total L3 sizes")
        low, high, total = (hw[key] for key in slices)
        if low >= high or low + high > total:
            raise ValueError("inconsistent asymmetric_l3 slice sizes or total")
        if "l3_cache_bytes" in hw:
            size = hw["l3_cache_bytes"]
            if not (low <= size <= high if pinned else size == total):
                raise ValueError("inconsistent l3_cache_bytes for affinity")
    elif any(key in hw for key in slices):
        raise ValueError("L3 slice sizes require asymmetric_l3")


def validate_run_dir(run_dir: Path, manifest_sha: str, *, data_root: Path | None = None) -> list[str]:
    errors: list[str] = []
    rel = run_dir.relative_to(data_root or ROOT / "data")
    if len(rel.parts) != 3:
        return [f"{run_dir}: expected data/<platform-slug>/<github-username>/<run-id>/"]

    slug, gh_user, run_id = rel.parts
    if not SLUG_RE.match(slug):
        errors.append(f"{run_dir}: invalid platform slug {slug!r} (use lowercase kebab-case, e.g. apple-m4-max)")
    if not GH_USER_RE.match(gh_user):
        errors.append(f"{run_dir}: invalid GitHub username {gh_user!r}")
    if not RUN_ID_RE.match(run_id):
        errors.append(f"{run_dir}: invalid run directory {run_id!r} (expected e.g. 20261217-macos-arm64-7481eea2)")

    sub_path = run_dir / "submission.json"
    hw_path = run_dir / "hardware.json"
    tc_path = run_dir / "toolchain.json"
    csv_path = run_dir / "results.csv"
    for req in (sub_path, hw_path, tc_path, csv_path):
        if not req.is_file():
            errors.append(f"{run_dir}: missing required file {req.name}")

    for f in run_dir.rglob("*"):
        if f.is_file():
            scan_text_for_pii(f, errors)

    if errors:
        return errors

    try:
        sub = json.loads(sub_path.read_text())
        hw = json.loads(hw_path.read_text(), object_pairs_hook=hardware_object)
        tc = json.loads(tc_path.read_text())
    except Exception as exc:
        return [f"{run_dir}: malformed JSON: {exc}"]

    if not all(isinstance(item, dict) for item in (sub, hw, tc)):
        return [f"{run_dir}: submission, hardware and toolchain must be JSON objects"]
    if sub.get("platform_slug") != slug:
        errors.append(f"{sub_path}: platform_slug {sub.get('platform_slug')!r} != directory {slug!r}")
    if sub.get("github_user") != gh_user:
        errors.append(f"{sub_path}: github_user {sub.get('github_user')!r} != directory {gh_user!r}")
    ph_sha = sub.get("perfecthash_commit", "")
    if not isinstance(ph_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", ph_sha):
        errors.append(f"{sub_path}: perfecthash_commit must be an exact 40-char lowercase git SHA (got {ph_sha!r})")
    archived = (sub.get("manifest_sha256") == PRE_ABI3_SHA and ph_sha == PRE_ABI3_COMMIT) or (
        sub.get("schema_version") == 1 and ph_sha == LEGACY_COMMIT
        and sub.get("manifest_sha256") in LEGACY_MANIFEST_SHAS
    )
    if sub.get("manifest_sha256") != manifest_sha and not archived:
        errors.append(f"{sub_path}: manifest_sha256 mismatch ({sub.get('manifest_sha256')} != {manifest_sha})")
    if hw.get("platform_slug") != slug:
        errors.append(f"{hw_path}: platform_slug {hw.get('platform_slug')!r} != directory {slug!r}")

    try:
        validate_hardware(hw, sub.get("affinity", "default"))
    except ValueError as exc:
        errors.append(f"{hw_path}: {exc}")

    # Validate toolchain.json provenance & compilation flag capture
    ph_src_meta = tc.get("perfecthash_source", {})
    if not isinstance(ph_src_meta, dict) or ph_src_meta.get("git_commit") != ph_sha:
        errors.append(f"{tc_path}: perfecthash_source.git_commit != submission.json perfecthash_commit")
    if not tc.get("compilers_and_tools") or not tc.get("cmake_configuration") or not tc.get("benchmark_invocations"):
        errors.append(f"{tc_path}: must record compilers_and_tools, cmake_configuration, and benchmark_invocations")
    cmake = tc.get("cmake_configuration")
    if not isinstance(cmake, dict):
        errors.append(f"{tc_path}: cmake_configuration must be a JSON object")
    else:
        for field in ("c_compiler", "cxx_compiler"):
            if cmake.get(field) is not None and not isinstance(cmake[field], str):
                errors.append(f"{tc_path}: cmake_configuration.{field} must be a string or null")
    if "aot_compilations" not in tc or not isinstance(tc["aot_compilations"], dict):
        errors.append(f"{tc_path}: missing aot_compilations dictionary")

    with csv_path.open(encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        cols = set(reader.fieldnames or [])
        missing = REQUIRED_RESULT_COLS - cols
        if missing:
            errors.append(f"{csv_path}: missing columns {sorted(missing)}")
            return errors
        rows = list(reader)

    version = sub.get("schema_version")
    toolchain_version = tc.get("schema_version")
    if (type(version) is not int or type(toolchain_version) is not int or
            version not in (1, 2) or toolchain_version != version):
        errors.append(f"{run_dir}: unknown or mismatched submission and toolchain schema versions")
    invocations = tc.get("benchmark_invocations")
    if not isinstance(invocations, dict):
        errors.append(f"{tc_path}: benchmark_invocations must be a JSON object")
    else:
        try:
            validate_cpu_results(run_dir / "raw", sub, hw, tc, rows)
        except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError, argparse.ArgumentError) as exc:
            errors.append(f"{run_dir}: {exc}")

    if len(rows) < 24:
        errors.append(f"{csv_path}: too few benchmark rows ({len(rows)}; expected >= 24)")

    for idx, r in enumerate(rows, 2):
        try:
            ns = float(r["ns_per_key"])
            gk = float(r["gkeys_per_s"])
            samples = int(r["samples"])
            queries = int(r["queries"])
            other_times = ("q1_ns_per_key", "q3_ns_per_key", "min_ns_per_key",
                           "compile_unit_us", "compile_cold_us", "compile_warm_us")
            if any(not math.isfinite(float(r[k])) for k in other_times if r.get(k)):
                errors.append(f"{csv_path}:{idx}: non-finite time")
                break
            if not (math.isfinite(ns) and math.isfinite(gk) and ns > 0 and gk > 0
                    and samples >= 5 and queries > 0):
                errors.append(f"{csv_path}:{idx}: non-positive timing or insufficient samples")
                break
        except Exception as exc:
            errors.append(f"{csv_path}:{idx}: numeric parse error: {exc}")
            break

    return errors


# Browser submissions are a closed, independent format. Keep snapshot names
# out of discovery without relying on the presence of a submission.json marker.
WASM_FILES = {"submission.json", "wasm_environment.json", "results.csv"}
WASM_SNAPSHOTS = {"leaderboard.json", "leaderboard.csv", "all_runs.json", "all_runs.csv"}
WASM_METADATA = {"schema_version", "platform_slug", "device_display", "os", "browser_engine"}
WASM_SUBMISSION = WASM_METADATA | {
    "track", "device_category", "github_user", "github_user_id", "submitted_utc",
    "perfecthash_commit", "dataset_id", "number_of_keys", "key_bits", "preset_id",
    "layout_id", "primary_hash", "simd128", "oracle_verified", "edge_challenge_verified",
}
WASM_ENVIRONMENT = WASM_METADATA | {
    "hardware_concurrency", "wasm_simd128", "cross_origin_isolated", "screen_logical",
    "device_pixel_ratio", "webgl_renderer_hint", "ua_platform_hint", "ua_model_hint",
    "plausibility_flags",
}
WASM_HASHES = {
    "MultiplyShiftRX", "MultiplyShiftR", "XorShiftMultiplyRX", "Mulshrolate2RX",
    "MultiplyXorShiftMultiplyRX", "Mulshrolate4RX",
}
WASM_LAYOUTS = {
    "classic": "ClassicPow2", "bipartite": "BipartitePow2",
    "fastrange": "FastRange", "fastrange_skew": "FastRangeSkew",
}
WASM_CHM_TIERS = {"AOT_WASM_SIMD128", "RawDog_WASM_SIMD128", "RawDog_WASM_Scalar", "Generic_WASM_Chm01"}
WASM_OTHER_TIERS = {
    "CompactPilot_WASM": ("CompactPilot", "SplitMix64Pilot"),
    "Baseline_WASM_FlatHash": ("LinearProbe50", "Fibonacci"),
    "Baseline_WASM_BinarySearch": ("SortedArray", "LowerBound"),
    "Baseline_JS_Map": ("JSMap", "EngineHash"),
}
WASM_DATASETS = {
    "hologram-31016": (31016, "keys/HologramWorld-31016.keys",
                       "e6e92342755fcb4991b3eac489d35ca463e8592193b0904e99756ca7f69450be"),
    "mshtml-37209": (37209, "data/mshtml-37209.keys",
                     "e0f1ba54b60ce817bc5e148f06c121e0889fb078701d616385b8ef9cf6b9599c"),
}


def discover_wasm_runs(data_root: Path) -> list[Path]:
    if data_root.is_symlink():
        raise ValueError("data-wasm cannot be a symlink")
    if not data_root.exists():
        return []
    dirs = [data_root]
    for depth in range(3):
        next_dirs = []
        for parent in dirs:
            for path in sorted(parent.iterdir()):
                if path.is_symlink():
                    raise ValueError(f"unexpected symlink: {path}")
                if depth == 0 and path.name in WASM_SNAPSHOTS:
                    if not path.is_file() or path.stat().st_mode & 0o111:
                        raise ValueError(f"invalid snapshot file: {path}")
                    continue
                if not path.is_dir():
                    raise ValueError(f"unexpected file under data-wasm: {path}")
                next_dirs.append(path)
        dirs = next_dirs
    return dirs


def wasm_object(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def wasm_text(value: str, field: str) -> None:
    if (not isinstance(value, str) or not 1 <= len(value) <= 128 or not value.isprintable()
            or not value.strip() or value.lstrip()[0] in "=+-" or "@" in value or ".." in value
            or re.search(r"[<>/\\\[\]]", value)):
        raise ValueError(f"unsafe or invalid text in {field}")
    # Inspect decoded strings too. A four-part browser version can look like
    # an address, but never exempt a private or shared network prefix.
    for match in re.finditer(r"(?<![0-9])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9])", value):
        parts = list(map(int, match.group().split(".")))
        if max(parts) > 255:
            continue
        a, b = parts[:2]
        private = (a == 10 or (a == 127 and any(parts[1:])) or (a == 192 and b == 168) or (a == 172 and 16 <= b <= 31)
                   or (a == 100 and 64 <= b <= 127))
        if private or field != "browser_engine" or not re.search(
                r"\b(?:Chrome|Chromium|Firefox|Safari|Edge|WebKit) v?$", value[:match.start()], re.I):
            raise ValueError(f"IPv4 address in {field}")
    if re.search(r"::|(?:\b[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}\b|(?:\b[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b"
                 r"|\b(?:cookie|token|authorization)\s*[:=]", value, re.I):
        raise ValueError(f"private identifier in {field}")


def wasm_engine_slug(browser: str) -> str:
    """Use the demo's engine identifier for paths and leaderboard groups."""
    match = re.search(r"\((WebKit|V8|SpiderMonkey)\)$", browser)
    return match[1].lower() if match else "browser"


def validate_wasm_metadata(sub: dict, env: dict, slug: str, user: str, run_id: str) -> None:
    if not isinstance(sub, dict) or sub.keys() - {"chm_table"} != WASM_SUBMISSION:
        raise ValueError("unexpected or missing submission.json fields")
    if not isinstance(env, dict) or env.keys() != WASM_ENVIRONMENT:
        raise ValueError("unexpected or missing wasm_environment.json fields")
    if (sub["schema_version"] != "1.0.0" or sub["track"] != "wasm" or sub["platform_slug"] != slug
            or sub["github_user"] != user or type(sub["github_user_id"]) is not int or sub["github_user_id"] <= 0):
        raise ValueError("invalid WASM schema, track, platform or GitHub identity")
    if any(sub[k] != env[k] for k in WASM_METADATA):
        raise ValueError("inconsistent WASM environment metadata")
    for k in ("device_display", "device_category", "os", "browser_engine"):
        wasm_text(sub[k], k)
    sha = sub["perfecthash_commit"]
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("invalid perfecthash_commit")
    stamp = sub["submitted_utc"]
    if not isinstance(stamp, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|\+00:00)", stamp):
        raise ValueError("expected ISO-8601 UTC submitted_utc")
    # Only parse through whole seconds for consistent fractions on Python 3.10+.
    day = datetime.fromisoformat(stamp[:19]).date().isoformat().replace("-", "")
    engine_slug = wasm_engine_slug(sub["browser_engine"])
    if run_id != f"{day}-{sub['os'].lower()}-{engine_slug}-{sha[:8]}":
        raise ValueError("expected YYYYMMDD-os-engine-shortsha matching submission.json")
    dataset = sub["dataset_id"]
    if (not isinstance(dataset, str) or dataset not in WASM_DATASETS
            or type(sub["number_of_keys"]) is not int or sub["number_of_keys"] != WASM_DATASETS[dataset][0]
            or type(sub["key_bits"]) is not int or sub["key_bits"] != 32):
        raise ValueError("invalid WASM dataset, number_of_keys or key_bits")
    if (sub["preset_id"] not in ("standard", "thorough") or sub["layout_id"] not in (*WASM_LAYOUTS, "compact_pilot")
            or sub["primary_hash"] not in (*WASM_HASHES, "CompactPilot")):
        raise ValueError("invalid WASM preset, layout or primary hash")
    if (sub["layout_id"] == "compact_pilot") != (sub["primary_hash"] == "CompactPilot"):
        raise ValueError("CompactPilot layout and hash must agree")
    if sub["oracle_verified"] is not True or sub["edge_challenge_verified"] is not True:
        raise ValueError("missing oracle or edge challenge verification")
    if (type(sub["simd128"]) is not bool or env["wasm_simd128"] is not sub["simd128"]
            or type(env["cross_origin_isolated"]) is not bool):
        raise ValueError("invalid WASM capability flags")
    cores = env["hardware_concurrency"]
    ratio = env["device_pixel_ratio"]
    if cores is not None and (type(cores) is not int or cores <= 0):
        raise ValueError("invalid hardware_concurrency")
    if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("invalid device_pixel_ratio")
    screen = env["screen_logical"]
    if screen is not None:
        wasm_text(screen, "screen_logical")
        if not re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", screen):
            raise ValueError("invalid screen_logical")
    for k in ("webgl_renderer_hint", "ua_platform_hint", "ua_model_hint"):
        if env[k] is not None:
            wasm_text(env[k], k)
    if not isinstance(env["plausibility_flags"], list):
        raise ValueError("expected a list of plausibility_flags")
    for flag in env["plausibility_flags"]:
        wasm_text(flag, "plausibility_flags")


@cache
def wasm_keys(dataset: str) -> tuple[int, ...]:
    # Use the native runner's source cache when available. A fresh checkout
    # needs only the fixed public fixture, never a URL or revision from a PR.
    n, path, digest = WASM_DATASETS[dataset]
    revision = "045bdaf655153351bf48e8f914cd6669ca29354b"
    local = ROOT / ".cache/perfecthash-src" / path
    bundled = ROOT / "harness" / Path(path).name
    if bundled.is_file():
        local = bundled
    if local.is_file():
        with local.open("rb") as fp:
            raw = fp.read(4 * n + 1)
    else:
        url = f"https://raw.githubusercontent.com/tpn/perfecthash/{revision}/{path}"
        try:
            with urlopen(url, timeout=15) as response:
                raw = response.read(4 * n + 1)
        except (OSError, HTTPException) as exc:
            raise ValueError(f"cannot download canonical keys, retry or provide .cache/perfecthash-src/{path}") from exc
    if len(raw) != n * 4 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"canonical {dataset} key file failed verification")
    return struct.unpack(f"<{n}I", raw)


def verify_wasm_chm(table: dict, layout: str, keys: tuple[int, ...]) -> None:
    """Rebuild Chm01 from the submitted seeds and verify every canonical slot."""
    n = len(keys)
    total = table["number_of_table_elements"]
    bank1, bank2 = table["bank1_elements"], table["bank2_elements"]
    name = table["hash_name"]
    s1, s2, s3, s4, s5 = table["seeds"]
    shift, r1, r2 = s3 & 31, (s3 >> 8) & 31, (s3 >> 16) & 31
    fast = layout in ("fastrange", "fastrange_skew")

    # Bound all allocations first. Even 16-bit entries cost at least 16 bits
    # each under the 256 bits/key limit. The demo also uses enlarged banks.
    if bank1 + bank2 != total or not 2 * n <= total <= 16 * n:
        raise ValueError("inconsistent Chm01 table size")
    if fast:
        if min(bank1, bank2) < n:
            raise ValueError("undersized FastRange bank")
        index_mask = 0xffff  # Both canonical datasets fit in 16 bits.
    else:
        if layout not in ("classic", "bipartite") or bank1 & (bank1 - 1):
            raise ValueError("invalid power-of-two Chm01 layout")
        if bank2 != (0 if layout == "classic" else bank1):
            raise ValueError("inconsistent Chm01 banks")
        if name != "MultiplyShiftR" and 1 << (32 - shift) > bank1:
            raise ValueError("Chm01 shift exceeds bank capacity")
        index_mask = total // 2 - 1

    # PhWasmChm01VerticesForHash uses unsigned 32-bit products and rotates.
    mask = 0xffffffff

    def rotr(x, bits):
        return ((x >> bits) | (x << (32 - bits))) & mask

    left, right = [], []
    degree = [0] * total
    incident = [0] * total
    for i, key in enumerate(keys):
        if name == "XorShiftMultiplyRX":
            a, b = (key ^ (key >> r1)), (key ^ (key >> r2))
        else:
            a = b = key
        a, b = (a * s1) & mask, (b * s2) & mask
        if name == "MultiplyShiftR":
            if fast:
                a, b = rotr(a, shift), rotr(b, r1)
            else:
                a, b = (a >> shift) & (bank1 - 1), (b >> r1) & (bank1 - 1)
        elif name == "MultiplyXorShiftMultiplyRX":
            a = ((a ^ (a >> r1)) * s4) & mask
            b = ((b ^ (b >> r2)) * s5) & mask
        elif name == "Mulshrolate2RX":
            a, b = rotr(a, r1), rotr(b, r2)
        elif name == "Mulshrolate4RX":
            a, b = (rotr(a, r1) * s4) & mask, (rotr(b, r2) * s5) & mask
        elif name not in ("MultiplyShiftRX", "XorShiftMultiplyRX"):
            raise ValueError("unsupported Chm01 hash")

        if fast:
            a, b = (a * bank1) >> 32, (b * bank2) >> 32
        elif name != "MultiplyShiftR":
            a, b = a >> shift, b >> shift
        if bank2:
            b += bank1
        if a == b:
            raise ValueError("Chm01 self-loop")
        left.append(a)
        right.append(b)
        degree[a] += 1
        degree[b] += 1
        incident[a] ^= i
        incident[b] ^= i

    # Each leaf's XOR of incident edge IDs gives its sole remaining edge.
    leaves = [v for v, count in enumerate(degree) if count == 1]
    peeled = []
    while leaves:
        v = leaves.pop()
        if not degree[v]:
            continue
        i = incident[v]
        w = left[i] ^ right[i] ^ v
        peeled.append(v)
        incident[w] ^= i
        degree[w] -= 1
        if degree[w] == 1:
            leaves.append(w)
    if len(peeled) != n:
        raise ValueError("Chm01 seeds leave a cycle")

    assigned = [0] * total
    for v in reversed(peeled):
        i = incident[v]
        w = left[i] ^ right[i] ^ v
        assigned[v] = (i - assigned[w]) & index_mask
    for i, (a, b) in enumerate(zip(left, right)):
        if (assigned[a] + assigned[b]) & index_mask != i:
            raise ValueError("Chm01 lookup failed to reproduce the key index")


def wasm_element_bits(layout: str, n: int, elements: int) -> int:
    # Check every row, including secondary hashes in a sweep. Only the
    # primary table has bank and seed metadata for a full reconstruction.
    fast = layout in ("fastrange", "fastrange_skew")
    bits = 16 if fast or (n <= 32767 and elements <= 65536) else 32
    if not 2 * n <= elements <= 256 * n // bits or (not fast and elements & (elements - 1)):
        raise ValueError("invalid Chm01 element count for dataset and layout")
    return bits


def validate_wasm_table(sub: dict, rows: list[dict]) -> None:
    table = sub.get("chm_table")
    if sub["primary_hash"] == "CompactPilot":
        primary = [r for r in rows if r["tier"] == "CompactPilot_WASM"]
    else:
        primary = [r for r in rows if r["tier"] in WASM_CHM_TIERS and r["hash"] == sub["primary_hash"]]
    if not any(r["contract"] == "throughput" for r in primary):
        raise ValueError("missing primary throughput measurement")
    if table is None:
        return
    counts = ("number_of_table_elements", "bank1_elements", "bank2_elements")
    if not isinstance(table, dict) or table.keys() != {"hash_name", "seeds", "bits_per_key", *counts}:
        raise ValueError("unexpected or missing chm_table fields")
    if (sub["layout_id"] not in WASM_LAYOUTS or table["hash_name"] != sub["primary_hash"]
            or sub["primary_hash"] not in WASM_HASHES):
        raise ValueError("inconsistent chm_table hash or layout")
    seeds = table["seeds"]
    if (not isinstance(seeds, list) or len(seeds) != 5
            or any(type(s) is not int or not 0 <= s <= 0xffffffff for s in seeds)):
        raise ValueError("expected five uint32 seeds")
    bpk = table["bits_per_key"]
    if type(bpk) not in (int, float) or not 8 <= bpk <= 256:
        raise ValueError("invalid bits_per_key")
    if any(type(table[k]) is not int for k in counts):
        raise ValueError("expected integer chm_table sizes")
    total = table["number_of_table_elements"]
    if any(int(r["elements"]) != total for r in primary):
        raise ValueError("inconsistent primary Chm01 measurement")
    n = sub["number_of_keys"]
    bits = wasm_element_bits(sub["layout_id"], n, total)
    if bpk != ((total * bits * 100 + n // 2) // n) / 100:
        raise ValueError("bits_per_key disagrees with Chm01 table size")
    verify_wasm_chm(table, sub["layout_id"], wasm_keys(sub["dataset_id"]))


def validate_wasm_result(row: dict, sub: dict) -> None:
    if row["cpu"] != sub["device_display"] or row["os"] != sub["os"]:
        raise ValueError("device or OS differs from submission.json")
    if row["fixture"] != sub["dataset_id"] or row["n"] != str(sub["number_of_keys"]):
        raise ValueError("inconsistent fixture or n")
    for k in ("elements", "samples", "queries"):
        if not re.fullmatch(r"[1-9][0-9]*", row[k]):
            raise ValueError(f"invalid {k}")
    if int(row["samples"]) < 7 or int(row["queries"]) < 256:
        raise ValueError("insufficient samples or queries")
    tier, contract = row["tier"], row["contract"]
    if contract not in ("throughput", "latency"):
        raise ValueError("invalid WASM contract")
    if tier in WASM_CHM_TIERS:
        if row["hash"] not in WASM_HASHES or row["graph"] != WASM_LAYOUTS.get(sub["layout_id"]):
            raise ValueError("invalid Chm01 hash or graph")
        bits = wasm_element_bits(sub["layout_id"], sub["number_of_keys"], int(row["elements"]))
        if tier == "RawDog_WASM_SIMD128" and (not sub["simd128"] or contract != "throughput"):
            raise ValueError("RawDog SIMD128 requires SIMD support and a throughput row")
    elif tier in WASM_OTHER_TIERS:
        if (row["graph"], row["hash"]) != WASM_OTHER_TIERS[tier]:
            raise ValueError("graph or hash does not match WASM tier")
        if tier in ("Baseline_JS_Map", "Baseline_WASM_BinarySearch") and row["elements"] != row["n"]:
            raise ValueError("inconsistent baseline element count")
        bits = 32
    else:
        raise ValueError("invalid WASM tier")
    # The AOT family uses the same tier code for its wasm32 variant.
    wide = tier.endswith("_SIMD128")
    isa = "JS" if tier == "Baseline_JS_Map" else "wasm32"
    if wide and sub["simd128"]:
        isa = "wasm-simd128"
    if (row["isa"] != isa or row["bits"] != str(bits) or row["width"] != ("4" if wide else "1")):
        raise ValueError("inconsistent WASM capabilities or element width")
    values = []
    for k in ("ns_per_key", "q1_ns_per_key", "q3_ns_per_key", "min_ns_per_key", "gkeys_per_s"):
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", row[k]):
            raise ValueError(f"invalid {k}")
        value = float(row[k])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"expected finite positive {k}")
        values.append(value)
    ns, q1, q3, minimum, gkeys = values
    floor = 0.20 if contract == "throughput" else 0.55
    if contract == "latency" and tier == "Baseline_WASM_BinarySearch" and int(row["n"]) >= 31016:
        floor = 2.50
    if not floor <= ns <= 50000:
        raise ValueError(f"{tier} {contract} outside {floor}..50000 ns/key")
    # The submission protocol specifies an absolute 0.015 Gkeys/s tolerance.
    # Snapshots always derive the actual rate from the median.
    if not minimum <= q1 <= ns <= q3 * 1.001 or not 1 / ns - 0.015 <= gkeys <= 1 / ns + 0.015:
        raise ValueError("inconsistent quartiles or gkeys_per_s")


def read_wasm_run(run_dir: Path, *, data_root: Path) -> tuple[dict, list[dict]]:
    rel = run_dir.relative_to(data_root)
    if len(rel.parts) != 3:
        raise ValueError("expected data-wasm/<device-slug>/<github-user>/<run-id>/")
    slug, user, run_id = rel.parts
    if (not 2 <= len(slug) <= 48 or not SLUG_RE.fullmatch(slug)
            or not GH_USER_RE.fullmatch(user) or not RUN_ID_RE.fullmatch(run_id)):
        raise ValueError("invalid device slug, GitHub user or run ID")
    for directory in (data_root, run_dir.parent.parent, run_dir.parent, run_dir):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("expected real directories under data-wasm")
    files = list(run_dir.iterdir())
    if {p.name for p in files} != WASM_FILES:
        raise ValueError("expected only submission.json, wasm_environment.json and results.csv")
    for path in files:
        if (path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o111
                or path.stat().st_size > 256 * 1024):
            raise ValueError(f"{path.name} must be a regular non-executable file of at most 256 KiB")

    try:
        sub, env = [json.loads((run_dir / name).read_text(encoding="utf-8"), object_pairs_hook=wasm_object)
                    for name in ("submission.json", "wasm_environment.json")]
        validate_wasm_metadata(sub, env, slug, user, run_id)
        with (run_dir / "results.csv").open(encoding="utf-8", newline="") as fp:
            reader = csv.reader(fp, strict=True)
            if next(reader, None) != list(RESULT_COLUMNS):
                raise ValueError("expected the exact 19-column results.csv header")
            rows = []
            for line, fields in enumerate(reader, 2):
                if len(fields) != len(RESULT_COLUMNS):
                    raise ValueError(f"results.csv:{line}: expected 19 fields")
                row = dict(zip(RESULT_COLUMNS, fields))
                try:
                    validate_wasm_result(row, sub)
                except ValueError as exc:
                    raise ValueError(f"results.csv:{line}: {exc}") from exc
                rows.append(row)
        if not 8 <= len(rows) <= 64:
            raise ValueError("expected 8..64 WASM result rows")
        if len({(r["tier"], r["hash"], r["contract"]) for r in rows}) != len(rows):
            raise ValueError("duplicate WASM measurement")
        sizes = {}
        for row in rows:
            if row["tier"] in WASM_CHM_TIERS and sizes.setdefault(row["hash"], row["elements"]) != row["elements"]:
                raise ValueError("inconsistent Chm01 element counts for the same hash")
        if {r["contract"] for r in rows if not r["tier"].startswith("Baseline_")} != {"throughput", "latency"}:
            raise ValueError("missing PerfectHash throughput or latency")
        # Validate shapes and length limits before scanning free-form text.
        errors = []
        for path in files:
            scan_text_for_pii(path, errors)
        if errors:
            raise ValueError("; ".join(errors))
        validate_wasm_table(sub, rows)
    except (csv.Error, OverflowError, RecursionError) as exc:
        raise ValueError("malformed WASM submission") from exc
    return sub, rows


def validate_wasm_run_dir(run_dir: Path, *, data_root: Path | None = None) -> list[str]:
    try:
        read_wasm_run(run_dir, data_root=data_root or ROOT / "data-wasm")
    except (ValueError, OSError) as exc:
        return [f"{run_dir}: {exc}"]
    return []


def discover_runs(data_root: Path) -> list[Path]:
    return [sub.parent for sub in sorted(data_root.glob("*/*/*/submission.json"))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Specific run directories to validate (default: both tracks)")
    parser.add_argument("--allow-empty", action="store_true", help="Succeed when neither track has submissions")
    args = parser.parse_args()

    manifest_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    wasm_root = ROOT / "data-wasm"
    if args.paths:
        # Collapse ".." without following links in a submitted WASM path.
        runs, wasm = [], []
        for path in args.paths:
            path = Path(os.path.abspath(path))
            if path.is_relative_to(wasm_root):
                wasm.append(path)
            elif len(path.parents) >= 3 and path.parents[2].resolve() == wasm_root:
                wasm.append(wasm_root.joinpath(*path.parts[-3:]))
            elif path.resolve().is_relative_to(ROOT / "data"):
                runs.append(path.resolve())
            else:
                sys.exit("Expected a run under data/ or data-wasm/")
    else:
        runs = discover_runs(ROOT / "data")
        try:
            wasm = discover_wasm_runs(wasm_root)
        except (OSError, ValueError) as exc:
            sys.exit(f"ERROR: {exc}")

    if not runs and not wasm:
        if args.allow_empty:
            print("No submissions yet (--allow-empty).", file=sys.stderr)
            return
        sys.exit("No submissions found under data/ or data-wasm/")

    all_errors: list[str] = []
    for r in runs:
        all_errors.extend(validate_run_dir(r, manifest_sha))
    for r in wasm:
        # Fail fast, in particular when a canonical fixture is unavailable.
        errors = validate_wasm_run_dir(r)
        if errors:
            all_errors.extend(errors)
            break

    if all_errors:
        for e in all_errors:
            print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Validated {len(runs)} native and {len(wasm)} browser WASM submission(s).")


if __name__ == "__main__":
    main()
