"""Unified Phase 2 VLM harness for arrival and tile-offload spectra."""

from __future__ import annotations

import argparse
import csv
import json
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import openvino_genai as ovg
from PIL import Image

from phase2.arrival_traces import (
    ArrivalTrace,
    generate_arrival_trace,
    read_trace_csv,
    trace_diagnostics,
    write_trace_csv,
)
from phase2.offload_plan import (
    make_tile_plan,
    plan_signature,
    reassemble_tile_features,
    validate_tile_plan,
)
from phase2.interval_metrics import intersection_duration, point_in_intervals
from phase2.p7_policy import (
    POLICY_NAMES,
    RoutingDecision,
    RoutingObservation,
    choose_routing,
    config_hash,
    load_policy_config,
)


@dataclass(frozen=True)
class TileTask:
    request_id: int
    tile_index: int
    planned_device: str
    enqueue_s: float
    pixels: np.ndarray


@dataclass(frozen=True)
class TileResult:
    request_id: int
    tile_index: int
    planned_device: str
    actual_device: str
    enqueue_s: float
    start_s: float
    end_s: float
    previous_device_end_s: float
    device_idle_before_s: float
    feature: np.ndarray


@dataclass(frozen=True)
class WorkerDone:
    device: str


@dataclass
class RequestState:
    request_id: int
    frame_id: str
    planned_arrival_s: float
    arrival_s: float
    routing_start_s: float
    routing_end_s: float
    plan: tuple[str, ...]
    pixels_by_tile: tuple[np.ndarray, ...]
    routing_policy: str
    selected_npu_tiles: int
    previous_npu_tiles: int
    policy_overhead_ms: float
    gpu_tiles_observed: int
    npu_tiles_observed: int
    decoder_requests_observed: int
    decision: RoutingDecision | None
    tile_results: dict[int, TileResult] = field(default_factory=dict)
    join_ready_s: float | None = None
    second_group_enqueued: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        default="/data/project-03/models/InternVL2-1B-int4-ov",
    )
    parser.add_argument("--frames-dir", default="data/frames")
    parser.add_argument("--spatial-tiles", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--thumbnail", action="store_true")
    parser.add_argument("--npu-tiles", type=int, required=True)
    parser.add_argument("--routing-policy", choices=POLICY_NAMES, default="fixed")
    parser.add_argument("--policy-config")
    parser.add_argument(
        "--execution-mode", choices=("parallel", "serial"), default="parallel"
    )
    parser.add_argument(
        "--serial-order", choices=("GPU_FIRST", "NPU_FIRST")
    )
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--target-scv", type=float, required=True)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--trace-in")
    parser.add_argument("--trace-out", required=True)
    parser.add_argument("--trace-diagnostics-out", required=True)
    parser.add_argument("--config-out", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tiles-out", required=True)
    args = parser.parse_args()
    if args.requests < 2:
        parser.error("--requests must be at least 2")
    if args.rate <= 0:
        parser.error("--rate must be positive")
    if args.target_scv < 0:
        parser.error("--target-scv must be nonnegative")
    if args.warmups < 0 or args.max_tokens <= 0:
        parser.error("--warmups must be nonnegative and --max-tokens positive")
    if args.execution_mode == "serial" and args.serial_order is None:
        parser.error("--serial-order is required in serial execution mode")
    if args.execution_mode == "parallel" and args.serial_order is not None:
        parser.error("--serial-order is valid only in serial execution mode")
    if args.routing_policy != "fixed" and not args.policy_config:
        parser.error("--policy-config is required for dynamic routing")
    return args


def compile_model(
    core: ov.Core, model_dir: Path, stem: str, device: str, *, reshape: bool = False
) -> ov.CompiledModel:
    model = core.read_model(str(model_dir / f"openvino_{stem}.xml"))
    if reshape:
        model.reshape([1, 3, 448, 448])
    started = time.perf_counter()
    compiled = core.compile_model(model, device)
    print(
        stem,
        device,
        "compile_s",
        round(time.perf_counter() - started, 3),
        "execution_devices",
        compiled.get_property("EXECUTION_DEVICES"),
        flush=True,
    )
    return compiled


def preprocess_frame(path: Path, spatial_tiles: int, thumbnail: bool) -> list[np.ndarray]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    if spatial_tiles == 1:
        crops = [image]
    else:
        candidates = [
            (columns, spatial_tiles // columns)
            for columns in range(1, spatial_tiles + 1)
            if spatial_tiles % columns == 0
        ]
        columns, rows = min(
            candidates,
            key=lambda pair: abs((pair[0] / pair[1]) - (width / height)),
        )
        resized = image.resize(
            (columns * 448, rows * 448), Image.Resampling.BICUBIC
        )
        crops = [
            resized.crop(
                (
                    column * 448,
                    row * 448,
                    (column + 1) * 448,
                    (row + 1) * 448,
                )
            )
            for row in range(rows)
            for column in range(columns)
        ]
        if thumbnail:
            crops.append(image)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensors = []
    for crop in crops:
        array = np.asarray(
            crop.resize((448, 448), Image.Resampling.BICUBIC), dtype=np.float32
        ) / 255.0
        array = ((array - mean) / std).transpose(2, 0, 1)
        tensors.append(np.ascontiguousarray(array[None], dtype=np.float32))
    return tensors


def load_trace(args: argparse.Namespace) -> ArrivalTrace:
    if args.trace_in:
        trace = read_trace_csv(args.trace_in)
        expected = (args.requests, args.rate, args.target_scv, args.seed)
        actual = (trace.requests, trace.rate, trace.target_scv, trace.seed)
        if actual != expected:
            raise ValueError(f"trace metadata {actual} does not match CLI {expected}")
    else:
        trace = generate_arrival_trace(
            requests=args.requests,
            rate=args.rate,
            target_scv=args.target_scv,
            seed=args.seed,
            match_duration=True,
        )
    write_trace_csv(trace, args.trace_out)
    diagnostics = trace_diagnostics(
        trace,
        service_thresholds_s={"gpu_warm": 0.068, "npu_warm": 0.094},
    )
    diagnostics_path = Path(args.trace_diagnostics_out)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    return trace


def write_csv(path: str | Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    frame_paths = sorted(Path(args.frames_dir).rglob("*.jpg"))
    if not frame_paths:
        raise RuntimeError(f"no JPG frames found under {args.frames_dir}")

    frames = [
        preprocess_frame(path, args.spatial_tiles, args.thumbnail)
        for path in frame_paths
    ]
    total_tiles = len(frames[0])
    if any(len(frame) != total_tiles for frame in frames):
        raise RuntimeError("preprocessed frames have inconsistent tile counts")
    if not 0 <= args.npu_tiles <= total_tiles:
        raise ValueError(
            f"--npu-tiles {args.npu_tiles} invalid for {total_tiles} total tiles"
        )
    policy_config = (
        load_policy_config(args.policy_config) if args.policy_config else None
    )
    if policy_config and total_tiles != 5:
        raise ValueError("P7 policy config requires exactly five image tiles")
    policy_config_digest = config_hash(policy_config) if policy_config else ""
    print("Loaded frames:", len(frames), "tiles per frame:", total_tiles, flush=True)

    trace = load_trace(args)
    diagnostics = trace_diagnostics(trace)
    print(
        "Trace:",
        trace.trace_hash,
        "target_scv",
        trace.target_scv,
        "realized_scv",
        round(float(diagnostics["realized_scv"]), 6),
        "duration_s",
        round(trace.planned_duration_s, 6),
        flush=True,
    )

    core = ov.Core()
    compiled_vision = {
        device: compile_model(
            core, model_dir, "vision_embeddings_model", device, reshape=True
        )
        for device in ("GPU", "NPU")
    }
    compiled_text = compile_model(core, model_dir, "text_embeddings_model", "GPU")
    compiled_language = compile_model(core, model_dir, "language_model", "GPU")
    vision_requests = {
        device: compiled.create_infer_request()
        for device, compiled in compiled_vision.items()
    }
    text_request = compiled_text.create_infer_request()
    language_request = compiled_language.create_infer_request()
    tokenizer = ovg.Tokenizer(str(model_dir))

    question = "Describe the main objects in this image in one sentence."
    raw_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "<image>\n" + question}],
        add_generation_prompt=True,
    )
    if raw_prompt.count("<image>") != 1:
        raise RuntimeError("chat template must contain exactly one image marker")
    prompt = raw_prompt.replace(
        "<image>",
        "<img>" + "<IMG_CONTEXT>" * (256 * total_tiles) + "</img>",
    )
    input_ids = np.asarray(
        tokenizer.encode(prompt, add_special_tokens=False).input_ids.data
    ).copy().astype(np.int64)
    marker = np.asarray(
        tokenizer.encode("<IMG_CONTEXT>", add_special_tokens=False).input_ids.data
    ).ravel()
    if marker.size != 1:
        raise RuntimeError("IMG_CONTEXT must tokenize to exactly one token")
    image_positions = input_ids == int(marker[0])
    if int(image_positions.sum()) != 256 * total_tiles:
        raise RuntimeError("visual token count does not match tile count")
    prompt_length = input_ids.shape[1]

    stop_ids = {int(tokenizer.get_eos_token_id())}
    for text in ("<|im_end|>", "</s>"):
        encoded = np.asarray(
            tokenizer.encode(text, add_special_tokens=False).input_ids.data
        ).ravel()
        if encoded.size == 1:
            stop_ids.add(int(encoded[0]))

    def infer_tile(pixels: np.ndarray, device: str) -> np.ndarray:
        output = vision_requests[device].infer({"pixel_values": pixels})
        feature = np.array(next(iter(output.values())), copy=True)
        if feature.shape != (1, 256, 896):
            raise RuntimeError(f"unexpected {device} feature shape {feature.shape}")
        return feature

    def decode(visual: np.ndarray) -> dict[str, Any]:
        prep_started = time.perf_counter()
        embedding_output = text_request.infer({"input": input_ids})
        embedding = np.array(next(iter(embedding_output.values())), copy=True)
        embedding[image_positions] = visual.reshape(-1, 896)
        prep_ms = (time.perf_counter() - prep_started) * 1000

        language_request.reset_state()
        current = embedding
        attention_mask = np.ones((1, prompt_length), dtype=np.int64)
        position_ids = np.arange(prompt_length, dtype=np.int64)[None, :]
        generated: list[int] = []
        decode_started = time.perf_counter()
        ttft_ms = 0.0
        for step in range(args.max_tokens):
            output = language_request.infer(
                {
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                    "inputs_embeds": current,
                    "beam_idx": np.array([0], dtype=np.int32),
                }
            )
            token = int(np.argmax(next(iter(output.values()))[0, -1]))
            if step == 0:
                ttft_ms = (time.perf_counter() - decode_started) * 1000
            if token in stop_ids:
                break
            generated.append(token)
            if step == args.max_tokens - 1:
                break
            next_output = text_request.infer(
                {"input": np.array([[token]], dtype=np.int64)}
            )
            current = np.array(next(iter(next_output.values())), copy=True)
            position_ids = np.array(
                [[prompt_length + len(generated) - 1]], dtype=np.int64
            )
            attention_mask = np.ones(
                (1, prompt_length + len(generated)), dtype=np.int64
            )
        return {
            "prep_ms": prep_ms,
            "decode_ms": (time.perf_counter() - decode_started) * 1000,
            "ttft_internal_ms": ttft_ms,
            "output_tokens": len(generated),
            "caption": tokenizer.decode(generated),
        }

    print("Warmups:", args.warmups, flush=True)
    warmup_device_last_end: dict[str, float] = {}
    for _ in range(args.warmups):
        for device in ("GPU", "NPU"):
            warm_features = []
            for tile in frames[0]:
                warm_features.append(infer_tile(tile, device))
                warmup_device_last_end[device] = time.perf_counter()
            decode(np.concatenate(warm_features, axis=0))

    device_queues = {device: queue.Queue() for device in ("GPU", "NPU")}
    completion_queue: queue.Queue[TileResult | WorkerDone] = queue.Queue()
    decoder_queue: queue.Queue[tuple[RequestState, np.ndarray] | None] = queue.Queue()
    all_groups_enqueued = threading.Event()
    states: dict[int, RequestState] = {}
    request_rows: list[dict[str, Any]] = []
    tile_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    run_start = time.perf_counter()
    outstanding_lock = threading.Lock()
    device_outstanding = {"GPU": 0, "NPU": 0}
    decoder_outstanding = [0]

    def tile_worker(device: str) -> None:
        previous_end = warmup_device_last_end.get(device, run_start)
        try:
            while True:
                task = device_queues[device].get()
                if task is None:
                    return
                if not isinstance(task, TileTask):
                    raise TypeError(f"unexpected tile task {type(task)}")
                started = time.perf_counter()
                try:
                    feature = infer_tile(task.pixels, device)
                finally:
                    with outstanding_lock:
                        device_outstanding[device] -= 1
                ended = time.perf_counter()
                completion_queue.put(
                    TileResult(
                        request_id=task.request_id,
                        tile_index=task.tile_index,
                        planned_device=task.planned_device,
                        actual_device=device,
                        enqueue_s=task.enqueue_s,
                        start_s=started,
                        end_s=ended,
                        previous_device_end_s=previous_end,
                        device_idle_before_s=max(0.0, started - previous_end),
                        feature=feature,
                    )
                )
                previous_end = ended
        except BaseException as error:
            errors.append(
                {
                    "stage": f"vision-{device}",
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )
        finally:
            completion_queue.put(WorkerDone(device))

    def enqueue_device_group(state: RequestState, device: str) -> int:
        enqueued_count = 0
        for tile_index, planned_device in enumerate(state.plan):
            if planned_device != device:
                continue
            enqueued = time.perf_counter()
            with outstanding_lock:
                device_outstanding[device] += 1
            device_queues[device].put(
                TileTask(
                    request_id=state.request_id,
                    tile_index=tile_index,
                    planned_device=device,
                    enqueue_s=enqueued,
                    pixels=state.pixels_by_tile[tile_index],
                )
            )
            enqueued_count += 1
        return enqueued_count

    def join_worker() -> None:
        finished_workers = 0
        try:
            while finished_workers < 2:
                item = completion_queue.get()
                if isinstance(item, WorkerDone):
                    finished_workers += 1
                    continue
                state = states[item.request_id]
                if item.tile_index in state.tile_results:
                    raise RuntimeError(
                        f"duplicate tile {item.tile_index} for request {item.request_id}"
                    )
                state.tile_results[item.tile_index] = item
                if args.execution_mode == "serial" and not state.second_group_enqueued:
                    first_device = args.serial_order.split("_", 1)[0]
                    second_device = "NPU" if first_device == "GPU" else "GPU"
                    first_indices = {
                        index for index, device in enumerate(state.plan)
                        if device == first_device
                    }
                    if first_indices.issubset(state.tile_results):
                        enqueue_device_group(state, second_device)
                        state.second_group_enqueued = True
                        if (
                            len(states) == args.requests
                            and all(item.second_group_enqueued for item in states.values())
                        ):
                            all_groups_enqueued.set()
                if len(state.tile_results) == total_tiles:
                    visual = reassemble_tile_features(
                        (
                            (index, result.feature)
                            for index, result in state.tile_results.items()
                        ),
                        total_tiles=total_tiles,
                    )
                    state.join_ready_s = time.perf_counter()
                    with outstanding_lock:
                        decoder_outstanding[0] += 1
                    decoder_queue.put((state, visual))
            incomplete = [
                (state.request_id, len(state.tile_results))
                for state in states.values()
                if len(state.tile_results) != total_tiles
            ]
            if incomplete:
                raise RuntimeError(f"incomplete requests after workers stopped: {incomplete}")
        except BaseException as error:
            errors.append(
                {
                    "stage": "join",
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )
        finally:
            decoder_queue.put(None)

    def decoder_worker() -> None:
        try:
            while True:
                item = decoder_queue.get()
                if item is None:
                    return
                state, visual = item
                decode_started = time.perf_counter()
                try:
                    decoded = decode(visual)
                finally:
                    with outstanding_lock:
                        decoder_outstanding[0] -= 1
                completed = time.perf_counter()
                tile_results = list(state.tile_results.values())
                vision_start = min(result.start_s for result in tile_results)
                vision_end = max(result.end_s for result in tile_results)
                row: dict[str, Any] = {
                    "request_id": state.request_id,
                    "frame_id": state.frame_id,
                    "trace_hash": trace.trace_hash,
                    "target_rate": trace.rate,
                    "realized_rate": trace.realized_rate,
                    "target_scv": trace.target_scv,
                    "realized_scv": diagnostics["realized_scv"],
                    "planned_arrival_s": state.planned_arrival_s,
                    "actual_arrival_s": state.arrival_s - run_start,
                    "arrival_lag_ms": (
                        (state.arrival_s - run_start) - state.planned_arrival_s
                    ) * 1000,
                    "tiles_total": total_tiles,
                    "tiles_gpu": sum(device == "GPU" for device in state.plan),
                    "tiles_npu": sum(device == "NPU" for device in state.plan),
                    "offload_fraction": sum(
                        device == "NPU" for device in state.plan
                    ) / total_tiles,
                    "tile_assignment": plan_signature(state.plan),
                    "execution_mode": args.execution_mode,
                    "serial_order": args.serial_order or "",
                    "routing_policy": state.routing_policy,
                    "selected_npu_tiles": state.selected_npu_tiles,
                    "previous_npu_tiles": state.previous_npu_tiles,
                    "policy_config_hash": policy_config_digest,
                    "policy_overhead_ms": state.policy_overhead_ms,
                    "policy_gpu_tiles_outstanding": state.gpu_tiles_observed,
                    "policy_npu_tiles_outstanding": state.npu_tiles_observed,
                    "policy_decoder_requests_outstanding": state.decoder_requests_observed,
                    "previous_arrivals_2s": (
                        state.decision.previous_arrivals_2s if state.decision else ""
                    ),
                    "previous_arrivals_10s": (
                        state.decision.previous_arrivals_10s if state.decision else ""
                    ),
                    "arrival_bin_2s": (
                        state.decision.arrival_bin_2s if state.decision else ""
                    ),
                    "arrival_bin_10s": (
                        state.decision.arrival_bin_10s if state.decision else ""
                    ),
                    "arrival_lookup_k": (
                        state.decision.arrival_lookup_k if state.decision else ""
                    ),
                    "policy_candidate_scores_s": (
                        state.decision.score_signature if state.decision else ""
                    ),
                    "policy_guard_reason": (
                        state.decision.guard_reason if state.decision else ""
                    ),
                    "routing_overhead_ms": (
                        state.routing_end_s - state.routing_start_s
                    ) * 1000,
                    "vision_start_s": vision_start - run_start,
                    "vision_end_s": vision_end - run_start,
                    "join_ready_s": state.join_ready_s - run_start,
                    "vision_wait_ms": (vision_start - state.arrival_s) * 1000,
                    "vision_total_ms": (vision_end - state.arrival_s) * 1000,
                    "vision_makespan_ms": (vision_end - vision_start) * 1000,
                    "join_wait_ms": (state.join_ready_s - vision_end) * 1000,
                    "decode_start_s": decode_started - run_start,
                    "decoder_wait_ms": (decode_started - vision_end) * 1000,
                    "external_ttft_ms": (
                        decode_started
                        + decoded["ttft_internal_ms"] / 1000
                        - state.arrival_s
                    ) * 1000,
                    "complete_s": completed - run_start,
                    "e2e_ms": (completed - state.arrival_s) * 1000,
                    "error": "",
                    "fallback_reason": "",
                    **decoded,
                }
                for device in ("GPU", "NPU"):
                    selected = [
                        result for result in tile_results if result.actual_device == device
                    ]
                    waits = [
                        (result.start_s - result.enqueue_s) * 1000
                        for result in selected
                    ]
                    services = [
                        (result.end_s - result.start_s) * 1000
                        for result in selected
                    ]
                    prefix = device.lower()
                    row[f"{prefix}_tile_wait_sum_ms"] = sum(waits)
                    row[f"{prefix}_tile_wait_max_ms"] = max(waits, default=0.0)
                    row[f"{prefix}_tile_service_sum_ms"] = sum(services)
                    row[f"{prefix}_tile_service_max_ms"] = max(services, default=0.0)
                request_rows.append(row)
        except BaseException as error:
            errors.append(
                {
                    "stage": "decoder",
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )

    vision_threads = [
        threading.Thread(target=tile_worker, args=(device,), name=f"vision-{device}")
        for device in ("GPU", "NPU")
    ]
    join_thread = threading.Thread(target=join_worker, name="vision-join")
    language_thread = threading.Thread(target=decoder_worker, name="decoder")
    for thread in vision_threads:
        thread.start()
    join_thread.start()
    language_thread.start()

    planned_arrivals = trace.arrivals_s
    previous_k = args.npu_tiles
    for request_id in range(args.requests):
        due = run_start + planned_arrivals[request_id]
        delay = due - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        arrival = time.perf_counter()
        routing_start = time.perf_counter()
        with outstanding_lock:
            gpu_observed = device_outstanding["GPU"]
            npu_observed = device_outstanding["NPU"]
            decoder_observed = decoder_outstanding[0]
        policy_started = time.perf_counter()
        decision = None
        selected_k = args.npu_tiles
        if policy_config is not None:
            observation = RoutingObservation(
                request_id=request_id,
                planned_arrival_s=float(planned_arrivals[request_id]),
                previous_arrivals_s=tuple(
                    float(value) for value in planned_arrivals[:request_id]
                ),
                gpu_tiles_outstanding=gpu_observed,
                npu_tiles_outstanding=npu_observed,
                decoder_requests_outstanding=decoder_observed,
                previous_k=previous_k,
            )
            decision = choose_routing(
                args.routing_policy,
                policy_config,
                observation,
                fixed_k=args.npu_tiles,
            )
            selected_k = decision.selected_k
        policy_ended = time.perf_counter()
        plan = make_tile_plan(
            total_tiles=total_tiles,
            npu_tiles=selected_k,
            request_id=request_id,
        )
        validate_tile_plan(
            plan, total_tiles=total_tiles, npu_tiles=selected_k
        )
        frame_index = request_id % len(frames)
        state = RequestState(
            request_id=request_id,
            frame_id=str(frame_paths[frame_index].relative_to(args.frames_dir)),
            planned_arrival_s=float(planned_arrivals[request_id]),
            arrival_s=arrival,
            routing_start_s=routing_start,
            routing_end_s=0.0,
            plan=plan,
            pixels_by_tile=tuple(frames[frame_index]),
            routing_policy=args.routing_policy,
            selected_npu_tiles=selected_k,
            previous_npu_tiles=previous_k,
            policy_overhead_ms=(policy_ended - policy_started) * 1000,
            gpu_tiles_observed=gpu_observed,
            npu_tiles_observed=npu_observed,
            decoder_requests_observed=decoder_observed,
            decision=decision,
        )
        states[request_id] = state
        previous_k = selected_k
        if args.execution_mode == "parallel":
            enqueue_device_group(state, "GPU")
            enqueue_device_group(state, "NPU")
            state.second_group_enqueued = True
        else:
            first_device = args.serial_order.split("_", 1)[0]
            second_device = "NPU" if first_device == "GPU" else "GPU"
            if enqueue_device_group(state, first_device) == 0:
                enqueue_device_group(state, second_device)
                state.second_group_enqueued = True
        state.routing_end_s = time.perf_counter()

    if args.execution_mode == "serial":
        if all(state.second_group_enqueued for state in states.values()):
            all_groups_enqueued.set()
        if not all_groups_enqueued.wait(timeout=600):
            raise RuntimeError("timed out waiting for serial second groups to enqueue")

    for device in ("GPU", "NPU"):
        device_queues[device].put(None)
    for thread in vision_threads:
        thread.join()
    join_thread.join()
    language_thread.join()

    language_intervals = [
        (
            run_start + float(row["decode_start_s"]),
            run_start + float(row["complete_s"]),
        )
        for row in request_rows
    ]
    all_tile_results = [
        result
        for state in states.values()
        for result in state.tile_results.values()
    ]
    gpu_intervals = [
        (result.start_s, result.end_s)
        for result in all_tile_results
        if result.actual_device == "GPU"
    ]
    rows_by_request = {int(row["request_id"]): row for row in request_rows}
    for request_id, state in states.items():
        row = rows_by_request.get(request_id)
        if row is None:
            continue
        gpu_request_intervals = [
            (result.start_s, result.end_s)
            for result in state.tile_results.values()
            if result.actual_device == "GPU"
        ]
        npu_request_intervals = [
            (result.start_s, result.end_s)
            for result in state.tile_results.values()
            if result.actual_device == "NPU"
        ]
        device_overlap_ms = 1000 * intersection_duration(
            gpu_request_intervals, npu_request_intervals
        )
        language_interval = [
            (
                run_start + float(row["decode_start_s"]),
                run_start + float(row["complete_s"]),
            )
        ]
        language_gpu_overlap_ms = 1000 * intersection_duration(
            language_interval, gpu_intervals
        )
        row["gpu_npu_overlap_ms"] = device_overlap_ms
        row["gpu_npu_overlap_fraction"] = (
            device_overlap_ms / float(row["vision_makespan_ms"])
            if float(row["vision_makespan_ms"]) > 0
            else 0.0
        )
        row["language_gpu_vision_overlap_ms"] = language_gpu_overlap_ms
        row["language_gpu_vision_overlap_fraction"] = (
            language_gpu_overlap_ms
            / ((float(row["complete_s"]) - float(row["decode_start_s"])) * 1000)
            if float(row["complete_s"]) > float(row["decode_start_s"])
            else 0.0
        )
        row["gpu_tiles_outstanding_at_arrival"] = sum(
            result.actual_device == "GPU"
            and result.enqueue_s < state.arrival_s < result.end_s
            for result in all_tile_results
        )
        row["npu_tiles_outstanding_at_arrival"] = sum(
            result.actual_device == "NPU"
            and result.enqueue_s < state.arrival_s < result.end_s
            for result in all_tile_results
        )
        row["decoder_requests_outstanding_at_arrival"] = sum(
            other.join_ready_s is not None
            and other.join_ready_s < state.arrival_s
            and run_start + float(rows_by_request[other.request_id]["complete_s"])
            > state.arrival_s
            for other in states.values()
            if other.request_id in rows_by_request
        )

    for state in states.values():
        for result in state.tile_results.values():
            tile_rows.append(
                {
                    "request_id": result.request_id,
                    "tile_index": result.tile_index,
                    "planned_device": result.planned_device,
                    "actual_device": result.actual_device,
                    "enqueue_s": result.enqueue_s - run_start,
                    "start_s": result.start_s - run_start,
                    "end_s": result.end_s - run_start,
                    "queue_wait_ms": (result.start_s - result.enqueue_s) * 1000,
                    "service_ms": (result.end_s - result.start_s) * 1000,
                    "previous_device_end_s": result.previous_device_end_s - run_start,
                    "device_idle_before_ms": result.device_idle_before_s * 1000,
                    "language_overlap_ms": 1000 * intersection_duration(
                        [(result.start_s, result.end_s)], language_intervals
                    ),
                    "language_overlap_fraction": intersection_duration(
                        [(result.start_s, result.end_s)], language_intervals
                    ) / (result.end_s - result.start_s),
                    "language_busy_at_start": int(
                        point_in_intervals(result.start_s, language_intervals)
                    ),
                    "feature_shape": "x".join(map(str, result.feature.shape)),
                }
            )

    request_fields = (
        "request_id", "frame_id", "trace_hash", "target_rate", "realized_rate",
        "target_scv", "realized_scv", "planned_arrival_s", "actual_arrival_s",
        "arrival_lag_ms", "tiles_total", "tiles_gpu", "tiles_npu",
        "offload_fraction", "tile_assignment", "execution_mode", "serial_order",
        "routing_policy", "selected_npu_tiles", "previous_npu_tiles",
        "policy_config_hash", "policy_overhead_ms",
        "policy_gpu_tiles_outstanding", "policy_npu_tiles_outstanding",
        "policy_decoder_requests_outstanding", "previous_arrivals_2s",
        "previous_arrivals_10s", "arrival_bin_2s", "arrival_bin_10s",
        "arrival_lookup_k", "policy_candidate_scores_s", "policy_guard_reason",
        "routing_overhead_ms",
        "vision_start_s", "vision_end_s", "join_ready_s", "vision_wait_ms", "vision_total_ms",
        "vision_makespan_ms", "join_wait_ms", "gpu_tile_wait_sum_ms",
        "gpu_tile_wait_max_ms", "gpu_tile_service_sum_ms",
        "gpu_tile_service_max_ms", "npu_tile_wait_sum_ms",
        "npu_tile_wait_max_ms", "npu_tile_service_sum_ms",
        "npu_tile_service_max_ms", "decode_start_s", "decoder_wait_ms",
        "prep_ms", "ttft_internal_ms", "external_ttft_ms", "decode_ms",
        "complete_s", "e2e_ms", "output_tokens", "caption", "error",
        "fallback_reason", "gpu_npu_overlap_ms", "gpu_npu_overlap_fraction",
        "language_gpu_vision_overlap_ms", "language_gpu_vision_overlap_fraction",
        "gpu_tiles_outstanding_at_arrival", "npu_tiles_outstanding_at_arrival",
        "decoder_requests_outstanding_at_arrival",
    )
    tile_fields = (
        "request_id", "tile_index", "planned_device", "actual_device",
        "enqueue_s", "start_s", "end_s", "queue_wait_ms", "service_ms",
        "previous_device_end_s", "device_idle_before_ms", "language_overlap_ms",
        "language_overlap_fraction", "language_busy_at_start", "feature_shape",
    )
    request_rows.sort(key=lambda row: int(row["request_id"]))
    tile_rows.sort(key=lambda row: (int(row["request_id"]), int(row["tile_index"])))
    write_csv(args.out, request_rows, request_fields)
    write_csv(args.tiles_out, tile_rows, tile_fields)

    config = {
        "model_dir": str(model_dir),
        "frames_dir": args.frames_dir,
        "frame_count": len(frames),
        "question": question,
        "prompt_length": prompt_length,
        "trace_in": args.trace_in,
        "spatial_tiles": args.spatial_tiles,
        "thumbnail": args.thumbnail,
        "tiles_total": total_tiles,
        "npu_tiles": args.npu_tiles,
        "routing_policy": args.routing_policy,
        "policy_config": args.policy_config or "",
        "policy_config_hash": policy_config_digest,
        "execution_mode": args.execution_mode,
        "serial_order": args.serial_order or "",
        "rate": args.rate,
        "target_scv": args.target_scv,
        "realized_scv": diagnostics["realized_scv"],
        "requests": args.requests,
        "seed": args.seed,
        "warmups": args.warmups,
        "max_tokens": args.max_tokens,
        "trace_hash": trace.trace_hash,
        "completed_requests": len(request_rows),
        "tile_records": len(tile_rows),
        "errors": errors,
    }
    config_path = Path(args.config_out)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

    print("Completed:", len(request_rows), "of", args.requests, flush=True)
    print("Tile records:", len(tile_rows), "expected", args.requests * total_tiles)
    if request_rows:
        e2e = np.array([float(row["e2e_ms"]) for row in request_rows])
        print(
            "e2e_ms p50",
            round(float(np.median(e2e)), 2),
            "p95",
            round(float(np.percentile(e2e, 95)), 2),
            flush=True,
        )
    if errors or len(request_rows) != args.requests or len(tile_rows) != args.requests * total_tiles:
        raise RuntimeError(
            f"errors={errors} completed={len(request_rows)}/{args.requests} "
            f"tiles={len(tile_rows)}/{args.requests * total_tiles}"
        )


if __name__ == "__main__":
    main()

