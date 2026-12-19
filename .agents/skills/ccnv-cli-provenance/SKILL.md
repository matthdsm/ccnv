---
name: ccnv-cli-provenance
description: Use when adding or modifying ccnv CLI subcommands or flags in src/ccnv/cli.py, stage QC JSON outputs, SHA-256 input/output provenance fingerprints, or Galaxy tool wrappers under galaxy/.
---

# ccnv CLI Provenance and Galaxy Parity

Every CLI subcommand in `src/ccnv/cli.py` records deterministic `"run"` provenance and SHA-256 fingerprints in `<prefix>.ccnv.<stage>_qc.json` and maintains bidirectional CLI flag parity with Galaxy wrappers (`galaxy/`).

**Violating the letter of these rules fails provenance or Galaxy contract tests.**

## Required Subcommand Contract

Every subcommand in `src/ccnv/cli.py` must:

1. Accept `ctx: typer.Context` and run inside `_cli_run_context(...)`.
2. Expose `--checksum / --no-checksum` (default `True`), wrapped in `galaxy/` via `<expand macro="checksum_param"/>`.
3. Register its stage in `QCStage` and `_QC_STAGE_SUFFIX` for `qc_json_path` in `src/ccnv/models/config.py`.
4. Compute `"inputs"` and `"outputs"` via `compute_stage_fingerprints(...)` and embed `"run"` metadata via `resolve_run_metadata(...)` + `write_qc_json(...)` (in `src/ccnv/qc/sample.py`).
5. Mirror every long flag in `galaxy/*.xml` (and register new tools in `tests/galaxy_harness.py` `TOOL_SUBCOMMANDS`).

New flags on an existing subcommand are automatically captured (including defaults) in `run.parameters` via `ctx.params`, but still require a matching dataclass field in `src/ccnv/models/config.py` and matching `<param>`/`<command>` entry in `galaxy/*.xml`.

## `"run"` Provenance Payload & Fingerprints

- **Fields**: `tool`, `version`, `core_version`, `schema_version`, `command`, `argv`, `loglevel`, `parameters` (all resolved options including defaults + `checksum`), `started_at`, `duration_s`, `inputs`, `outputs`.
- **File entries**: role-keyed `{"path", "size_bytes", "sha256"}` dicts. When `--no-checksum` is passed, `sha256` is `null` (`None`) while `size_bytes`, `total_size_bytes`, and `count` stay populated.
- **Cohort input (`reference`)**: order-invariant `inputs.cohort` object `{"count", "total_size_bytes", "sha256"}` (SHA-256 over sorted per-file digests).
- **Bundled GRCh38 assets (`predict`)**: `"bundled:<resource>"` entries for auto-loaded GRCh38 cytobands (even under `--no-plot`) and genes (only under `--plot`).
- **Output exclusions**: record primary deliverables only; exclude the QC JSON itself and `.tbi`/`.csi` sidecar indexes.

## Verification

Run before finishing:

```bash
pixi run pytest -q tests/test_cli_provenance.py tests/test_provenance_checksums.py tests/test_contracts.py tests/test_galaxy.py
```

## Rationalizations to Reject

| Excuse | Reality |
| --- | --- |
| "It's a small utility subcommand; plain `json.dumps` is fine" | Every subcommand requires `ctx`, `_cli_run_context`, `--checksum`, `QCStage`, and `compute_stage_fingerprints`. |
| "I'll add the Galaxy XML flag later" | `tests/test_galaxy.py` enforces bidirectional `--long-flag` parity and fails immediately. |
| "I'll include the QC JSON or `.tbi` in `outputs`" | `outputs` holds primary deliverables only; QC JSON and `.tbi`/`.csi` sidecars are excluded. |
| "I'll skip `test_cli_provenance.py` for a single flag" | New flags change `run.parameters` and Galaxy parity; run the four targeted contract tests. |

## Red Flags — STOP

- Subcommand missing `ctx: typer.Context`, `_cli_run_context(...)`, or `--checksum / --no-checksum`
- Missing `QCStage` / `qc_json_path` mapping in `src/ccnv/models/config.py`
- Hand-rolled `"run"` dicts or missing `compute_stage_fingerprints(...)`
- Adding a CLI flag without updating `galaxy/*.xml`
