# Arrival-Aware VLM Placement on an Intel GPU and NPU

This repository is the artifact companion to **“When Should an Edge VLM Offload Vision to an NPU? Arrival-Aware Partial Placement on an Intel NUC.”** It contains the final serving pipeline, frozen arrival traces, validated outputs, analysis code, and publication-facing figures.

The central question is simple: for a five-tile vision request, how many tiles should run on the NPU instead of the GPU when the GPU also serves the language model?

![Only vision tiles move between accelerators; the language path remains on the GPU.](report/figures/paper/system_pipeline.png)

The answer is not “use the fastest accelerator.” GPU vision is faster in isolation, but it competes with embedding, prefill, and decoding. Partial NPU offload can protect that serialized GPU language path; excessive offload can instead build an NPU queue. The best split therefore depends on recent arrival structure and is usually an interior placement.

## Main findings

- **Interior placement dominates the endpoints.** Across 18 paired arrival traces, an interior split beats both all-GPU and all-NPU vision for median end-to-end latency on 18/18 traces and p95 latency on 17/18.
- **Arrival variance alone is insufficient.** Reordering the same interarrival gaps to increase temporal persistence worsens both p50 and p95 in all 24 matched endpoint cells.
- **The static baseline is selected on development workloads, not chosen after evaluation.** Fixed `k = 4` minimizes three-seed mean E2E p95 and external-TTFT p95 in 7 of 8 development cells.
- **A causal two-window policy generalizes.** Against fixed `k = 4`, it improves E2E p50 on 14/16 fresh traces and p95 on 10/16. Median changes are -4.75% and -2.14%, respectively; worst p95 harm is +3.90%.
- **More scheduler state is not automatically better.** A queue-aware policy often returns work to the already-contended GPU and performs worse than the simpler arrival policy.
- **Quality does not decline monotonically with offload.** Automatic and blinded-human checks do not show broad degradation, although `k = 3` has the clearest warning signal and the study does not establish semantic equivalence.

![Latency changes across arrival variability and placement.](report/figures/paper/arrival_offload_surface.png)

## Placement boundary

Each request produces five static 448 x 448 vision tiles. The action `k` is the number of tiles sent to the NPU:

| Action | GPU vision tiles | NPU vision tiles |
| ---: | ---: | ---: |
| `k = 0` | 5 | 0 |
| `k = 1` | 4 | 1 |
| `k = 2` | 3 | 2 |
| `k = 3` | 2 | 3 |
| `k = 4` | 1 | 4 |
| `k = 5` | 0 | 5 |

GPU and NPU vision workers run concurrently, then features are restored to tile order. Text embedding, visual-token insertion, prefill, and autoregressive decoding always execute on one serialized GPU worker. The NPU never runs the language model.

## Final arrival policy

The policy uses only arrivals observed before the current request. It counts prior arrivals in 2-second and 10-second windows, assigns each count to a bin, and applies a lookup frozen from development traces. Candidate actions were `k in {0, 2, 4, 5}`; the external-TTFT p95 objective selected only `k = 4` and `k = 5`.

| Prior arrivals in 2 s | 0-8 in 10 s | 9-12 in 10 s | 13+ in 10 s |
| --- | ---: | ---: | ---: |
| 0-1 | `k = 4` | `k = 4` | `k = 4` |
| 2-3 | `k = 5` | `k = 4` | `k = 4` |
| 4+ | `k = 5` | `k = 5` | `k = 5` |

The complete frozen lookup, development audit, and tie-breaking rule are in [`configs/phase2/p7_policy.json`](configs/phase2/p7_policy.json). Held-out policy results are in [`results/phase2/p11_policy/analysis/`](results/phase2/p11_policy/analysis/).

![Held-out results and the queue-aware negative result.](report/figures/paper/policy_results.png)

## Repository guide

| Path | Purpose |
| --- | --- |
| [`src/phase2/`](src/phase2/) | Final pipeline, trace generation, matrix runners, validators, policies, and analysis |
| [`configs/phase2/`](configs/phase2/) | Frozen traces, manifests, and policy configurations |
| [`results/phase2/`](results/phase2/) | Validated collections and derived tables used by the paper |
| [`results/README.md`](results/README.md) | Claim-to-artifact map and result-field guide |
| [`tests/phase2/`](tests/phase2/) | Unit and validation tests for traces, placement, matrices, policies, and analysis |
| [`report/make_paper_figures.py`](report/make_paper_figures.py) | Regenerates the public figures from committed result tables |
| [`report/figures/paper/`](report/figures/paper/) | Publication-facing PNG and PDF figures without internal experiment labels |
| [`data/frames/`](data/frames/) | Forty repeated performance frames from two Intel sample videos |

Historical filenames inside `phase2` retain chronological experiment identifiers so configurations, source snapshots, and result manifests continue to resolve. The public artifact map uses descriptive research claims rather than those internal identifiers.

## Analysis-only quick start

The committed tables and figures can be inspected without Intel accelerator hardware.

```bash
git clone https://github.com/RuiZhangg/cse291a-heterogeneous-vlm.git
cd cse291a-heterogeneous-vlm

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r configs/requirements-tested.txt
python -m pip install matplotlib pytest

mkdir -p cache/matplotlib
MPLCONFIGDIR=cache/matplotlib python report/make_paper_figures.py
PYTHONPATH=src python -m pytest tests/phase2 -q
```

The figure command reads only committed CSV files and writes to `report/figures/paper/`. No model download is needed for this path.

## Hardware reproduction

The measured system was an Intel NUC 16 Pro with an Intel Core Ultra 7 356H, integrated GPU and NPU, Ubuntu 24.04, Python 3.12.3, and OpenVINO 2026.1.0. The model is [`OpenVINO/InternVL2-1B-int4-ov`](https://huggingface.co/OpenVINO/InternVL2-1B-int4-ov), pinned to revision `3d04b8079cffb4aa6ebd27b80bcd0f54d8dffadb`.

Experiment launchers intentionally assume `/data/project-03` and keep models, environments, caches, temporary files, and raw runs inside that directory. On a compatible machine:

```bash
cd /data/project-03
python3.12 -m venv envs/openvino
source envs/openvino/bin/activate
python -m pip install -r configs/requirements-tested.txt
python -m pip install matplotlib pytest

python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="OpenVINO/InternVL2-1B-int4-ov",
    revision="3d04b8079cffb4aa6ebd27b80bcd0f54d8dffadb",
    local_dir="models/InternVL2-1B-int4-ov",
)
PY

bash src/phase2/run_p11_smoke.sh
```

The full held-out policy matrix is launched with `bash src/phase2/run_p11_matrix.sh`. It is a hardware experiment, not a quick example: the runner refuses a dirty tracked tree, snapshots the execution source, validates every configuration, and stops on the first invalid attempt. See [`src/phase2/README.md`](src/phase2/README.md) before launching a matrix.

## Input data and quality evaluation

Performance experiments repeatedly use 40 committed JPEG frames sampled from two Intel example videos:

- [People detection](https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4)
- [Person, bicycle, and car detection](https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4)

Output quality uses a frozen 100-image COCO subset with official reference captions. Redistributable selection metadata, generated captions, automatic metrics, the 64-token control, and mapped blinded-adjudication results are committed; COCO images themselves are not redistributed here.

## Scope

These results characterize one Intel NUC, one OpenVINO release, one quantized VLM, five-tile requests, one serialized GPU language worker, the tested rate and trace families, and one human annotator. They do not establish a universal placement rule, universal recovery interval, or semantic equivalence across devices and models.

## Citation

```bibtex
@misc{zhang2026arrivalawarevlm,
  author = {Rui Zhang},
  title = {When Should an Edge VLM Offload Vision to an NPU? Arrival-Aware Partial Placement on an Intel NUC},
  year = {2026},
  url = {https://github.com/RuiZhangg/cse291a-heterogeneous-vlm}
}
```
