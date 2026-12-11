# Experiment and Analysis Workflow

This directory contains the final experiment harness. Filenames retain chronological internal labels so frozen manifests and source snapshots remain resolvable; this guide groups them by role.

## Runtime path

[`pipeline_spectrum.py`](pipeline_spectrum.py) is the main request pipeline. It:

1. reads or generates a frozen arrival trace;
2. preprocesses each image into four spatial tiles plus one thumbnail tile;
3. asks [`offload_plan.py`](offload_plan.py) or [`p7_policy.py`](p7_policy.py) for the number of NPU tiles;
4. runs GPU and NPU vision work concurrently;
5. restores features to original tile order; and
6. submits embedding, prefill, and decoding to one serialized GPU language worker.

It writes request-level, tile-level, trace, trace-diagnostic, and resolved-configuration records. Requested and actual tile devices are both logged so fallback cannot silently enter an accepted matrix.

## Module groups

| Role | Files |
| --- | --- |
| Main runtime and placement | `pipeline_spectrum.py`, `offload_plan.py`, `p7_policy.py` |
| Arrival generation and descriptors | `arrival_traces.py`, `interval_metrics.py`, `*_trace_set.py` |
| Matrix planning and validation | `*_matrix.py`, `result_validation.py`, `validate_smoke.py`, `validate_mechanism_smoke.py` |
| Frozen policy construction | `build_p7_policy.py`, `build_p11_policy.py` |
| Experiment launchers | `run_*_smoke.sh`, `run_*_matrix.sh` |
| Derived tables and figures | `analyze_*.py` |

## Runner contract

Major launchers intentionally enforce a strict execution contract:

- the project root is `/data/project-03`;
- temporary files and caches stay under that root;
- the tracked worktree must be clean;
- the plan and policy are frozen before execution;
- source and tests are copied into the run directory;
- existing valid attempts are reused on resume;
- every attempt is validated immediately; and
- the matrix stops on the first invalid configuration.

Raw runs are written under `runs/phase2/` and are not tracked by Git. Curated collections and derived tables are copied into `results/phase2/` only after complete-matrix validation.

## Useful entry points

### Unit tests

```bash
PYTHONPATH=src python -m pytest tests/phase2 -q
```

Most tests exercise planning, trace construction, policy decisions, and validation without running model inference. A compatible OpenVINO installation is still recommended because some modules import runtime types.

### Held-out policy smoke test

```bash
bash src/phase2/run_p11_smoke.sh
```

### Full held-out policy matrix

```bash
bash src/phase2/run_p11_matrix.sh
```

This compares fixed placements with the two-window arrival policy, a rate-only alternative, and a constrained backlog guard across frozen held-out traces. It requires the Intel GPU/NPU system and is expected to take hours.

### Rebuild the final policy analysis

```bash
mkdir -p tmp/reproduce/p11 report/figures/reproduced
PYTHONPATH=src python -m phase2.analyze_p11_policy \
  --root results/phase2/p11_policy/collection \
  --output-dir tmp/reproduce/p11 \
  --figure-dir report/figures/reproduced

PYTHONPATH=src python -m phase2.analyze_p11_secondary \
  --analysis-dir tmp/reproduce/p11 \
  --figure-dir report/figures/reproduced
```

For the compact publication figures, prefer `python report/make_paper_figures.py`; it reads only committed analysis tables.

## Failure modes

- **No NPU device:** confirm `openvino.Core().available_devices` includes `NPU` before running hardware tests.
- **Unsupported dynamic shape or batch:** the accepted NPU path uses static one-tile calls; do not replace it with native dynamic batching without revalidating placement and outputs.
- **Dirty worktree refusal:** commit or intentionally set aside tracked changes before launching a major matrix.
- **Partial matrix:** do not analyze it as complete evidence. Inspect `status.tsv` and `matrix_validation.json`, fix the cause, then resume the same run root.
- **Silent device fallback:** reject the run if requested and actual per-tile devices disagree.
- **Cache or temporary-file spill:** use the runner-provided `TMPDIR`, `TMP`, `TEMP`, `MPLCONFIGDIR`, and `XDG_CACHE_HOME` values so project artifacts remain under `/data/project-03`.

## Change risks

Placement changes can alter feature order, accelerator concurrency, queue coupling, and numerical rounding. Any modification to tile routing, feature reassembly, worker serialization, or trace timing should be paired with unit tests, a smoke run, per-tile device audit, output-agreement check, and a newly frozen evaluation matrix.
