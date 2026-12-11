# Results and Artifact Guide

This directory is the data supplement for the project report. It separates validated collections from derived analysis and maps each paper claim to the smallest useful set of artifacts.

## Canonical evidence map

| Research claim | Primary data or table | Public figure | Analysis code |
| --- | --- | --- | --- |
| The best tile split changes with arrival variability and is usually interior | [`phase2/p2_offload_spectrum/target_surface.csv`](phase2/p2_offload_spectrum/target_surface.csv), [`trace_optima.csv`](phase2/p2_offload_spectrum/trace_optima.csv), [`interior_advantage.csv`](phase2/p2_offload_spectrum/interior_advantage.csv) | [`../report/figures/paper/arrival_offload_surface.png`](../report/figures/paper/arrival_offload_surface.png) | [`../src/phase2/analyze_p2_offload.py`](../src/phase2/analyze_p2_offload.py) |
| Concurrent GPU/NPU vision explains the regular-traffic gain | [`phase2/p4_serial_control/target_means.csv`](phase2/p4_serial_control/target_means.csv), [`order_effects.csv`](phase2/p4_serial_control/order_effects.csv) | [`../report/figures/paper/mechanism_summary.png`](../report/figures/paper/mechanism_summary.png), panel a | [`../src/phase2/analyze_p4_serial.py`](../src/phase2/analyze_p4_serial.py) |
| Offload protects the serialized GPU language path under irregular traffic | [`phase2/p2_offload_spectrum/target_surface.csv`](phase2/p2_offload_spectrum/target_surface.csv) | [`../report/figures/paper/mechanism_summary.png`](../report/figures/paper/mechanism_summary.png), panel b | [`../src/phase2/analyze_p2_offload.py`](../src/phase2/analyze_p2_offload.py) |
| Gap order and persistence matter beyond rate and SCV | [`phase2/p6b_m1/m1_surface.csv`](phase2/p6b_m1/m1_surface.csv), [`m1_paired_rho_effects.csv`](phase2/p6b_m1/m1_paired_rho_effects.csv) | [`../report/figures/paper/mechanism_summary.png`](../report/figures/paper/mechanism_summary.png), panel c | [`../src/phase2/analyze_p6b_m1.py`](../src/phase2/analyze_p6b_m1.py) |
| Queue state alone can produce a worse policy | [`phase2/p7_stationary/p7_stationary_aggregate.csv`](phase2/p7_stationary/p7_stationary_aggregate.csv) | [`../report/figures/paper/policy_results.png`](../report/figures/paper/policy_results.png), panel c | [`../src/phase2/analyze_p7_stationary.py`](../src/phase2/analyze_p7_stationary.py) |
| The two-window arrival policy generalizes to fresh rates, shapes, and seeds | [`phase2/p11_policy/analysis/p11_aggregate.csv`](phase2/p11_policy/analysis/p11_aggregate.csv), [`p11_policy_pairs.csv`](phase2/p11_policy/analysis/p11_policy_pairs.csv), [`p11_action_summary.csv`](phase2/p11_policy/analysis/p11_action_summary.csv) | [`../report/figures/paper/policy_results.png`](../report/figures/paper/policy_results.png), panels a-b | [`../src/phase2/analyze_p11_policy.py`](../src/phase2/analyze_p11_policy.py) |
| Placement does not cause a broad monotonic quality decline, but `k = 3` warrants caution | [`phase2/p9_quality/analysis/`](phase2/p9_quality/analysis/), [`phase2/p9_t64_control/analysis/`](phase2/p9_t64_control/analysis/), [`phase2/p9_human_adjudication/placement_summary.csv`](phase2/p9_human_adjudication/placement_summary.csv) | [`../report/figures/phase2/p9_quality_closure.png`](../report/figures/phase2/p9_quality_closure.png), [`p9_human_adjudication.png`](../report/figures/phase2/p9_human_adjudication.png) | [`../src/phase2/analyze_p9_quality.py`](../src/phase2/analyze_p9_quality.py), [`analyze_p9_human_adjudication.py`](../src/phase2/analyze_p9_human_adjudication.py) |

## Result-directory convention

Recent major studies use the following structure:

- `collection/`: validated run outputs, matrix plan, status, manifest, and summary.
- `raw/`: request- and tile-level records retained when needed for reanalysis.
- `analysis/`: deterministic derived tables used for figures and claims.
- `configs/phase2/` in the repository root: frozen arrival traces, trace diagnostics, selection manifests, and policy configurations.
- `report/figures/`: generated visualizations; `report/figures/paper/` contains the compact final set.

Some earlier final-study directories predate this exact layout, but retain equivalent validated CSVs at the study root. Their internal labels are preserved because run manifests and analysis scripts reference them.

## Key held-out policy table

[`phase2/p11_policy/analysis/p11_aggregate.csv`](phase2/p11_policy/analysis/p11_aggregate.csv) is the compact source for the final policy claim. For the `arrival` policy and `rate = all`:

| Metric | Fresh traces won vs. fixed `k = 4` | Median change | Worst change |
| --- | ---: | ---: | ---: |
| E2E p50 | 14/16 | -4.75% | +1.42% |
| E2E p95 | 10/16 | -2.14% | +3.90% |
| External TTFT p50 | 11/16 | -4.63% | +5.37% |
| External TTFT p95 | 11/16 | -2.07% | +3.22% |

Negative change means lower latency. [`p11_policy_pairs.csv`](phase2/p11_policy/analysis/p11_policy_pairs.csv) contains every trace-level paired comparison, and [`p11_run_metrics.csv`](phase2/p11_policy/analysis/p11_run_metrics.csv) contains absolute latency, queue, placement, and policy-overhead fields.

## Metrics

- `e2e_ms`: arrival-to-completion request latency.
- `external_ttft_ms`: arrival-to-first-generated-token latency measured outside the model worker.
- `p50`: median request latency within one trace.
- `p95`: 95th-percentile request latency within one trace.
- `decoder_wait_ms`: time waiting for the serialized GPU language worker.
- `gpu_subsystem_area` and `npu_subsystem_area`: time integrals of queued and active work, used as mechanism indicators rather than user-facing latency.
- `IDC`: index of dispersion for counts at a stated window length; unlike one global SCV value, it retains timescale-dependent burst structure.

## Quality artifacts

The frozen quality sample is described by [`../configs/phase2/p9_quality/coco_sample.tsv`](../configs/phase2/p9_quality/coco_sample.tsv) and its audit metadata. Generated captions for all six placements are in [`phase2/p9_quality/collection/coco_captions.csv`](phase2/p9_quality/collection/coco_captions.csv). The complete raw run is preserved under [`phase2/p9_quality/raw/`](phase2/p9_quality/raw/).

Automatic evaluation includes CLIPScore, CIDEr, ROUGE-L, and BLEU-4. The 64-token control is stored under [`phase2/p9_t64_control/`](phase2/p9_t64_control/). The blind annotation workbook remains private working material; only the decoded, mapped ratings and aggregate decisions needed to audit the reported result are committed under [`phase2/p9_human_adjudication/`](phase2/p9_human_adjudication/).

## Regenerate publication figures

From the repository root:

```bash
mkdir -p cache/matplotlib
MPLCONFIGDIR=cache/matplotlib python report/make_paper_figures.py
```

The script reads the exact CSVs listed above and rewrites the four files in `report/figures/paper/` as both PNG and PDF. It does not need OpenVINO, the model, or accelerator hardware.

## Validation boundaries

A completed matrix is accepted only after its validator reports every planned configuration as valid. The committed status and validation files distinguish successful first attempts, resumed attempts, and failures. Raw outputs are evidence; derived tables are conveniences. If a figure and a derived table ever disagree, the validated request-level collection and frozen analysis revision take precedence.
