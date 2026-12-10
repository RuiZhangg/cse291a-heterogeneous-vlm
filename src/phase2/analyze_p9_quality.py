import argparse
import csv
import json
import random
import re
from pathlib import Path


BOOTSTRAP_SEED = 2919001
BOOTSTRAP_SAMPLES = 10_000


def read_manifest(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    references = {int(row["image_id"]): json.loads(row["references_json"]) for row in rows}
    if len(references) != 100 or any(len(value) < 5 for value in references.values()):
        raise ValueError("expected 100 images with at least five references each")
    return references


def read_candidates(path, image_ids, expected_actions=tuple(range(6))):
    by_action = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            image_id = int(row["image_id"])
            action = int(row["npu_tiles"])
            if image_id not in image_ids:
                raise ValueError(f"unexpected image_id {image_id}")
            action_rows = by_action.setdefault(action, {})
            if image_id in action_rows:
                raise ValueError(f"duplicate action/image key {action}/{image_id}")
            action_rows[image_id] = row["caption"]
    expected = set(expected_actions)
    if set(by_action) != expected:
        raise ValueError(f"expected actions {expected}, got {set(by_action)}")
    if any(set(rows) != image_ids for rows in by_action.values()):
        raise ValueError("incomplete action/image matrix")
    return by_action


def text_tokens(text):
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


def normalized_edit_distance(left, right):
    left = text_tokens(left)
    right = text_tokens(right)
    if not left and not right:
        return 0.0
    previous = list(range(len(right) + 1))
    for i, left_token in enumerate(left, start=1):
        current = [i]
        for j, right_token in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left_token != right_token)))
        previous = current
    return previous[-1] / max(len(left), len(right))


def percentile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def paired_bootstrap_interval(deltas, seed=BOOTSTRAP_SEED, samples=BOOTSTRAP_SAMPLES):
    rng = random.Random(seed)
    count = len(deltas)
    means = [sum(deltas[rng.randrange(count)] for _ in range(count)) / count for _ in range(samples)]
    return percentile(means, 0.025), percentile(means, 0.975)


def coco_scores(references, candidates):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    ground_truth = {image_id: [{"caption": caption} for caption in captions] for image_id, captions in references.items()}
    result = {image_id: [{"caption": candidates[image_id]}] for image_id in references}
    tokenizer = PTBTokenizer()
    ground_truth = tokenizer.tokenize(ground_truth)
    result = tokenizer.tokenize(result)
    output = {}
    for name, scorer, index in (("BLEU_4", Bleu(4), 3), ("ROUGE_L", Rouge(), None), ("CIDEr", Cider(), None)):
        aggregate, per_image = scorer.compute_score(ground_truth, result)
        if index is not None:
            aggregate, per_image = aggregate[index], per_image[index]
        output[name] = (float(aggregate), {image_id: float(score) for image_id, score in zip(references, per_image)})
    return output


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(manifest, captions, output_dir, actions=tuple(range(6))):
    references = read_manifest(manifest)
    candidates = read_candidates(captions, set(references), actions)
    scores = {action: coco_scores(references, candidates[action]) for action in actions}
    image_ids = list(references)
    per_image_rows = []
    for action in actions:
        for image_id in image_ids:
            per_image_rows.append({
                "image_id": image_id,
                "npu_tiles": action,
                "exact_vs_k0": int(candidates[action][image_id] == candidates[0][image_id]),
                "normalized_edit_distance_vs_k0": normalized_edit_distance(candidates[action][image_id], candidates[0][image_id]),
                "BLEU_4": scores[action]["BLEU_4"][1][image_id],
                "ROUGE_L": scores[action]["ROUGE_L"][1][image_id],
                "CIDEr": scores[action]["CIDEr"][1][image_id],
                "caption": candidates[action][image_id],
            })
    summary_rows = []
    for action in actions:
        action_rows = [row for row in per_image_rows if row["npu_tiles"] == action]
        for metric in ("BLEU_4", "ROUGE_L", "CIDEr"):
            deltas = [scores[action][metric][1][image_id] - scores[0][metric][1][image_id] for image_id in image_ids]
            low, high = paired_bootstrap_interval(deltas)
            summary_rows.append({
                "npu_tiles": action,
                "metric": metric,
                "score": scores[action][metric][0],
                "paired_mean_per_image_delta_vs_k0": sum(deltas) / len(deltas),
                "paired_mean_delta_ci_low": low,
                "paired_mean_delta_ci_high": high,
                "exact_agreement_vs_k0": sum(row["exact_vs_k0"] for row in action_rows) / len(action_rows),
                "mean_normalized_edit_distance_vs_k0": sum(row["normalized_edit_distance_vs_k0"] for row in action_rows) / len(action_rows),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_samples": BOOTSTRAP_SAMPLES,
            })
    output_dir = Path(output_dir)
    write_csv(output_dir / "coco_reference_metrics.csv", summary_rows)
    write_csv(output_dir / "coco_per_image_metrics.csv", per_image_rows)
    metadata = {
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "images": len(references),
        "actions": list(actions),
        "primary_metrics": ["CIDEr", "ROUGE_L"],
        "secondary_metrics": ["BLEU_4"],
    }
    (output_dir / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return summary_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--captions", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--actions", default="0,1,2,3,4,5")
    args = parser.parse_args()
    actions = tuple(int(value) for value in args.actions.split(","))
    rows = analyze(args.manifest, args.captions, args.output_dir, actions)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
