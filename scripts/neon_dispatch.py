# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Distinguish measured NEON HashKeys dispatch from source-proven history."""
import re

DISPATCH_PROTOCOL = "rawdog-calls-v1"


def observed_dispatch(row: dict) -> str:
    """Classify every timed call, including changes within a single sample."""
    if "neon_rawdog_calls" not in row:
        return ""
    if row["tier"] != "HashKeys" or row["isa"] != "NEON" or row["status"] != "ok":
        raise ValueError("unexpected neon_rawdog_calls outside successful NEON HashKeys")
    calls = row["neon_rawdog_calls"]
    passes = row["queries"] // row["n"]
    if (not isinstance(calls, list) or len(calls) != 9
            or any(type(c) is not int or not 0 <= c <= passes for c in calls)):
        raise ValueError(f"expected 9 neon_rawdog_calls counts between 0 and {passes}")
    if not any(calls):
        return "static"
    return "rawdog" if all(c == passes for c in calls) else "mixed"


# Exact historical runner -> (PerfectHash revision, recorded fixture manifest).
# The early harness patch changed online lookup only. GraphNeon.c at that
# revision predates generated HashKeys loops.
STATIC_ONLY = "7481eea259da69a99d1c79136a0c17fc491a28fa"
ONLINE_PATCH = {
    "file": "harness/patches/rawdog-6hash-simd.patch",
    "sha256": "30f2456cd0b758f988634d5e732030ea65e9d385da92237fcdd11c4f190f4ea5",
}
PRE_ABI3 = (
    "ca03b8ccd5edf35497c3cecf240fe3545202e1de",
    "3f1f749b959538c39dbe1c580849f0e8a4fcb695e0a10f430677879331c32840",
)
ARCHIVED = {
    "4e6199bbd2b9aa09bf69e3f1550bed1c442de6dd": (
        STATIC_ONLY, "1bcdaa36333f18030066b1d42563ec35312bfe5fc09238e5c34c66160b34f80f"),
    "d0daf8881ce72f5f5e1963be6dedea68caa7ba31": PRE_ABI3,
    "9d4645280cb40dd36ce648874d609347528274f0": PRE_ABI3,
    "10d35c5895f6584ecdbc0f8e09ad5230ef8bbb35": (
        "4b9f128ae7c4578dacff03708f8b33682287d42c",
        "81a70af4852193c36fa0b804c79d3ca028c27e2101f2b2ff00e866e3512c5795"),
}


# Archived captures and the last runner before counters were introduced.
PRE_COUNTER_RUNNERS = {*ARCHIVED, "a4c9005d6aefc20d8de48851fb70b368d9694e6f"}


def can_report_dispatch(sub: dict, tc: dict) -> bool:
    """Require an explicit protocol in both records, even for non-Git runs."""
    if any(record.get("neon_dispatch_protocol") != DISPATCH_PROTOCOL
           or "benchmarks_repo_commit" not in record for record in (sub, tc)):
        return False
    runner = sub["benchmarks_repo_commit"]
    if runner != tc["benchmarks_repo_commit"]:
        return False
    # The runner writes an explicit null outside a Git checkout.
    return runner is None or (isinstance(runner, str) and re.fullmatch("[0-9a-f]{40}", runner) is not None
                              and runner not in PRE_COUNTER_RUNNERS)


def static_proven(row: dict, sub: dict, tc: dict) -> bool:
    runner = sub.get("benchmarks_repo_commit")
    revision = sub["perfecthash_commit"]
    source = tc.get("perfecthash_source", {})
    patches = [ONLINE_PATCH] if revision == STATIC_ONLY else []
    if (not isinstance(runner, str) or ARCHIVED.get(runner) != (revision, sub.get("manifest_sha256"))
            or tc.get("benchmarks_repo_commit") != runner or source.get("git_commit") != revision
            or sub.get("perfecthash_applied_patches") != patches or source.get("applied_patches") != patches):
        return False
    if revision == STATIC_ONLY:
        return True

    # Both later runners use Auto. Assigned16 disables ST2. MultiplyShiftRX
    # and the c24 MultiplyShiftR TRN2 case (mask 65535, shifts 16/16)
    # take the static branch before the emitter. c00 uses different seeds.
    return (row["n"] == "31016" and row["graph"] == "ClassicPow2" and row["elements"] == "65536"
            and row["bits"] == row.get("vertex_bits") == "16"
            and (row["id"], row["fixture"], row["hash"]) in {
                ("c01", "HologramWorld-31016", "MultiplyShiftRX"),
                ("c24", "Uniform32_31016", "MultiplyShiftR"),
                ("c25", "Uniform32_31016", "MultiplyShiftRX"),
            })


def winning_dispatch(winners: list[dict], sub: dict, tc: dict) -> tuple[str, str | None]:
    """Only label a tied NEON minimum if all of its NEON rows agree."""
    if "neon_dispatch" in winners[0]:
        # Submission validation recomputes each CSV value from raw/extra.jsonl.
        labels = {row["neon_dispatch"] for row in winners}
        if can_report_dispatch(sub, tc) and len(labels) == 1 and labels <= {"static", "rawdog", "mixed"}:
            return labels.pop(), "observed"
    elif ("neon_dispatch_protocol" not in sub and "neon_dispatch_protocol" not in tc
          and all(static_proven(row, sub, tc) for row in winners)):
        return "static", "inferred"
    return "unknown", None
