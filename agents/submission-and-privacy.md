# Submission Layout, Privacy Check, & Pull Request Guide

Read this guide before committing or pushing benchmark results.

---

## Browser and mobile WebAssembly

Use the [live demo](https://perfecthash.trent.me/demo/) with `hologram-31016`
or `mshtml-37209` and the Standard or Thorough preset. Review the public
GitHub login and numeric ID, device and browser labels, and coarse hardware
hints before sharing. Exclude IP addresses, raw user agents, cookies,
credentials, local paths and identifying device details.

The app submits exactly three regular, non-executable files (up to 256 KiB
each) under `data-wasm/<device-slug>/<github-user>/<YYYYMMDD-os-engine-sha8>/`.
Use a lowercase kebab-case device slug of 2–48 characters, the GitHub login,
the UTC submission date and the first eight digits of the PerfectHash SHA.
Run validation and rebuilds on a filesystem that preserves file modes.
Mounts that report every file as executable will fail the safety check.

- `submission.json` records schema `1.0.0`, track `wasm`, provenance,
  configuration, verification flags and the optional Chm01 table.
- `wasm_environment.json` records the matching device and browser, capabilities
  and plausibility flags. Both JSON formats reject unknown or duplicate keys.
- `results.csv` contains 8–64 rows in the demo's 19-column format, covering
  throughput and dependent latency with at least 7 samples and 256 queries.
  Median floors are 0.20 and 0.55 ns/key respectively, rising to 2.50 ns/key
  for binary search latency. Both contracts cap medians at 50,000 ns/key.

Run the same checks as CI before opening a PR.

```bash
python3 scripts/validate_submission.py --allow-empty
python3 scripts/rebuild_leaderboard.py --check
```

For each supplied Chm01 table, Python reconstructs the graph and checks every
key's lookup index. It verifies the SHA-256 of the canonical keys from a
pinned PerfectHash revision. For offline use, provide the matching
`keys/HologramWorld-31016.keys` and `data/mshtml-37209.keys` under
`.cache/perfecthash-src/`. Otherwise the validator fetches the needed fixture
from GitHub. These checks cannot authenticate a user's device or clock.

**Submit only the three run files.** Concurrent runs in distinct directories
can merge in any order. The default check validates and summarizes every
browser run while requiring up-to-date native snapshots and README tables.
Maintainers can separately run `python3 scripts/rebuild_leaderboard.py`
to generate `data-wasm/{leaderboard,all_runs}.{csv,json}` and add
`--check-wasm` to verify all snapshots. The fastest PerfectHash throughput
wins per dataset, device, OS and browser engine. Each run also reports its
best dependent latency and, when available, the speedup over JS Map
(JS Map ns/key divided by the winning ns/key).

## 1. Native CPU directory and file layout

Every native benchmark run lives under a deterministic 3-level path inside `data/`:

```text
data/<platform-slug>/<github-username>/<YYYYMMDD-os-arch-ph_short8>/
├── submission.json     # Canonical run metadata, exact 40-char PerfectHash git SHA, & manifest SHA-256
├── toolchain.json      # Full compiler versions, CMake -D flags, target compile flags, AOT flags, & CLI invocations
├── hardware.json       # Sanitized CPU/OS/cache/core-count metadata (zero PII!)
├── results.csv         # Normalized per-case median, Q1, Q3, min ns/key & Gkeys/s
└── raw/
    ├── aot-build.json  # Compiler versions, exact flags, & whole-unit AOT compile timings (paths scrubbed)
    ├── aot.jsonl       # Raw 9-sample nanosecond arrays for C++17 / C11 / Rust AOT tiers
    ├── online.jsonl    # Raw 9-sample nanosecond arrays + cold/warm JIT us for RawDog & LLVM
    └── extra.jsonl     # Raw 9-sample nanosecond arrays for SIMD HashKeys & CompactPilot
```

### Slug Naming Conventions (`<platform-slug>`)
`scripts/normalize_slug.py` produces lowercase kebab-case CPU/platform slugs:
- Apple Silicon: `apple-m1`, `apple-m1-max`, `apple-m2-ultra`, `apple-m3-max`, `apple-m4`, `apple-m4-pro`, `apple-m4-max`, `apple-m5`, `apple-m5-max`, `apple-m5-ultra`
- AMD x86_64: `amd-ryzen-9-9950x`, `amd-threadripper-pro-7975wx`, `amd-epyc-9575f`
- Intel x86_64: `intel-core-i9-14900k`, `intel-core-ultra-9-285k`, `intel-xeon-w-2275`, `intel-xeon-platinum-8570`
- ARM64: `nvidia-grace-neoverse-v2`, `aws-graviton4-neoverse-v2`, `arm-cortex-x925-gb10`, `arm-cortex-a725-gb10`, `qualcomm-snapdragon-x-elite`, `arm-cortex-a76-bcm2712`

Multiple contributors with the same CPU (e.g. two colleagues both running `apple-m4-max`) coexist cleanly under `data/apple-m4-max/<user1>/...` and `data/apple-m4-max/<user2>/...` with zero merge conflicts in `data/<slug>/`!

---

## 2. Privacy & Confidentiality Rules (Mandatory)

Before committing:
1. **Never commit confidential or pre-production hardware**: Only submit results from commercially announced, publicly shipping hardware.
2. **Never commit PII or private host details**: `hardware.json`, `submission.json`, and `raw/*` must **never** contain local machine hostnames, internal corporate domains, local OS usernames (`/Users/jane`, `/home/bob`, `C:\Users\jane`), email addresses, MAC addresses, or hardware serial numbers.
3. **Run the automated validator & leaderboard check**:
   ```bash
   python3 scripts/validate_submission.py
   python3 scripts/rebuild_leaderboard.py
   python3 scripts/rebuild_leaderboard.py --check
   ```
   All commands must exit with code `0`. The rebuild can also refresh
   browser snapshots. Leave `data-wasm/` out of native PRs.

### Memory and cache metadata

Preview the public fields with `python3 scripts/normalize_slug.py --probe-json`.
Use the same pin as the run, for example `--pin-cpu 6` on Linux or
`--pin-cpu 0:10` on Windows. A bare Windows CPU number selects group 0.
The preview reads topology without changing affinity.

| Optional field in `hardware.json` | Meaning |
| --- | --- |
| `memory_total_bytes` | Installed capacity where available. OS estimates can omit reserved memory or include partially populated blocks. |
| `memory_type` | DDR3/4/5, LPDDR3/4/4X/5/5X, HBM/2/2e/3/3e or Unified. |
| `memory_populated_dimms` | Populated modules or packages when distinguishable. Ranks and aggregate records do not establish a count. |
| `memory_configured_speed_mts` | Configured transfer rate reported by the system, in MT/s. Conflicting rates are omitted. |
| `memory_rated_speed_mts` | Highest reported module speed or recognized DDR4/DDR5 speed grade. A rating below the configured rate is omitted. |
| `cache_scope` | Identifies Windows or Linux cache records for the pinned logical processor. |
| `asymmetric_l3` | True if distinct L3 slices differ in size. |
| `l3_min_slice_bytes`, `l3_max_slice_bytes`, `l3_total_bytes` | Smallest, largest and summed L3 sizes, counting each shared slice once. |

Windows queries CIM and processor group masks. With a pin, `l3_cache_bytes`
can be 96 MiB on one chiplet and 32 MiB on another. Without a pin Windows
reports their sum and reports L1 data and L2 sizes only when uniform.
The Windows `max_clock_mhz` field comes from CIM `MaxClockSpeed`, which
can describe the base clock. Use the recorded sample frequencies to
interpret timings. If CIM times out, Windows can still report installed
capacity and a CPU name without the module details.

Linux uses readable SMBIOS devices or EDAC for installed capacity. When
unavailable, it estimates capacity from online blocks or `MemTotal`.
Linux speeds require access to SMBIOS records and may be absent. Run
without elevating privileges.
macOS uses `hw.memsize` and System Information. Apple Silicon may report only
capacity and type.

A warning such as 4800 MT/s configured versus 6000 MT/s rated is a prompt to
check XMP/EXPO and the intended test conditions. Firmware, CPU limits and
mixed modules can also explain a difference. The runner continues and
preserves the observed settings. Do not backfill older runs.

**Privacy** — Only the aggregate fields above belong in a submission.
The probe can recognize a speed grade in memory and discard the identifier.
Never include module part or serial numbers, asset tags, UUIDs, raw CIM,
SMBIOS or System Information output in results, screenshots or PR text.

---

## 3. Opening the native CPU pull request

1. Create a descriptive branch:
   ```bash
   git checkout -b results/<platform-slug>-<github-username>
   ```
2. Stage only your `data/<platform-slug>/<github-username>/...` directory plus the regenerated `data/leaderboard.{json,csv}` and `README.md`:
   ```bash
   git status
   git add data/ README.md
   git commit -m "Add <CPU Display Name> (<OS> <Arch>) benchmark results (@<github-username>)"
   ```
3. Push and open a PR using GitHub CLI (`gh`):
   - If the user does not have direct push access to `tpn/perfecthash-benchmarks`, fork and push cleanly with `gh repo fork tpn/perfecthash-benchmarks --remote=true` and open the PR against `tpn/perfecthash-benchmarks:main`:
   ```bash
   gh pr create --repo tpn/perfecthash-benchmarks \
     --title "Add <CPU Display Name> (<OS> <Arch>) results (@<github-username>)" \
     --body "Automated PerfectHash benchmark submission generated via \`AGENTS.md\` and verified with \`scripts/validate_submission.py\`."
   ```
