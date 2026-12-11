"""Analyze the completed blinded P9 human-caption adjudication workbook.

The input workbook remains in the untracked research journal.  This script
reads only cell values, joins the locked blinding key after annotation, and
writes de-identified, placement-mapped research tables and a summary figure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

ACTIONS = (0, 2, 3, 4)
LABELS = ("A", "B", "C", "D")
STRATA = ("random", "largest CIDEr decrease", "CIDEr-CLIP disagreement")
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL_NS = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
DOC_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _cell_column(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference).group(0)
    result = 0
    for char in letters:
        result = result * 26 + ord(char) - 64
    return result - 1


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    return ["".join(node.text or "" for node in item.findall(".//m:t", NS))
            for item in root.findall("m:si", NS)]


def read_xlsx_sheet(path: Path, sheet_name: str) -> list[list[object | None]]:
    """Read cell values from one XLSX worksheet using only the standard library."""
    with zipfile.ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in relationships.findall("r:Relationship", REL_NS)}
        sheet = next((item for item in workbook.findall("m:sheets/m:sheet", NS)
                      if item.attrib["name"] == sheet_name), None)
        if sheet is None:
            raise ValueError(f"worksheet not found: {sheet_name}")
        relationship_id = sheet.attrib[f"{{{DOC_REL}}}id"]
        target = PurePosixPath(targets[relationship_id])
        if not str(target).startswith("xl/"):
            target = PurePosixPath("xl") / target
        root = ET.fromstring(archive.read(str(target)))
        shared = _shared_strings(archive)
        output: list[list[object | None]] = []
        for row in root.findall("m:sheetData/m:row", NS):
            values: dict[int, object | None] = {}
            for cell in row.findall("m:c", NS):
                column = _cell_column(cell.attrib["r"])
                cell_type = cell.attrib.get("t")
                value_node = cell.find("m:v", NS)
                inline = cell.find("m:is", NS)
                if cell_type == "inlineStr" and inline is not None:
                    value: object | None = "".join(node.text or "" for node in inline.findall(".//m:t", NS))
                elif value_node is None:
                    value = None
                elif cell_type == "s":
                    value = shared[int(value_node.text)]
                elif cell_type == "b":
                    value = value_node.text == "1"
                elif cell_type in {"str", "e"}:
                    value = value_node.text
                else:
                    number = float(value_node.text)
                    value = int(number) if number.is_integer() else number
                values[column] = value
            width = max(values, default=-1) + 1
            output.append([values.get(index) for index in range(width)])
        return output


def table_records(rows: list[list[object | None]], required_header: str) -> list[dict[str, object | None]]:
    header_index = next((index for index, row in enumerate(rows) if row and row[0] == required_header), None)
    if header_index is None:
        raise ValueError(f"header not found: {required_header}")
    headers = [str(value) if value is not None else "" for value in rows[header_index]]
    records = []
    for row in rows[header_index + 1:]:
        if not row or row[0] in (None, ""):
            continue
        padded = row + [None] * (len(headers) - len(row))
        records.append(dict(zip(headers, padded)))
    return records


def parse_label_set(value: object | None) -> set[str]:
    """Parse None or a multi-label choice such as '[A, B]' or 'A, B'."""
    if value is None:
        return set()
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text or text.lower() == "none":
        return set()
    labels = {part.strip() for part in text.split(",") if part.strip()}
    invalid = labels.difference(LABELS)
    if invalid:
        raise ValueError(f"invalid blind labels: {sorted(invalid)}")
    return labels


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def analyze(workbook: Path, key_path: Path, manifest_path: Path, confidence_source: str) -> dict[str, object]:
    annotation = table_records(read_xlsx_sheet(workbook, "Annotation"), "Case ID")
    case_summary = table_records(read_xlsx_sheet(workbook, "Case Summary"), "Case ID")
    key_rows = read_csv(key_path)
    manifest = read_csv(manifest_path)

    if len(annotation) != 120 or len(case_summary) != 30 or len(key_rows) != 120 or len(manifest) != 30:
        raise ValueError("expected 120 annotation rows, 30 case rows, 120 key rows, and 30 manifest rows")
    key = {(row["case_id"], row["blind_label"]): row for row in key_rows}
    manifest_by_case = {row["case_id"]: row for row in manifest}
    if len(key) != 120 or len(manifest_by_case) != 30:
        raise ValueError("duplicate key or manifest entries")

    caption_rows = []
    seen = set()
    for row in annotation:
        case_id, label = str(row["Case ID"]), str(row["Label"])
        if (case_id, label) in seen or (case_id, label) not in key:
            raise ValueError(f"duplicate or unmapped caption: {(case_id, label)}")
        seen.add((case_id, label))
        if case_id not in manifest_by_case or label not in LABELS:
            raise ValueError(f"invalid case or label: {(case_id, label)}")
        for field in ("Factual 1–5", "Coverage 1–5", "Fluency 1–5"):
            if not isinstance(row[field], (int, float)) or not 1 <= int(row[field]) <= 5:
                raise ValueError(f"invalid {field} in {(case_id, label)}")
        if row["Hallucination"] not in {"None", "Minor", "Major", "Unsure"}:
            raise ValueError(f"invalid hallucination rating in {(case_id, label)}")
        if row["Incomplete"] not in {"No", "Yes", "Unsure"}:
            raise ValueError(f"invalid incomplete rating in {(case_id, label)}")
        if row["Acceptability"] not in {"Accept", "Borderline", "Reject"}:
            raise ValueError(f"invalid acceptability rating in {(case_id, label)}")
        mapping = key[(case_id, label)]
        caption_rows.append({
            "case_id": case_id,
            "image_id": int(mapping["image_id"]),
            "selection_stratum": mapping["selection_stratum"],
            "blind_label": label,
            "npu_tiles": int(mapping["npu_tiles"]),
            "caption": str(row["Caption"]),
            "factual": int(row["Factual 1–5"]),
            "coverage": int(row["Coverage 1–5"]),
            "fluency": int(row["Fluency 1–5"]),
            "hallucination": row["Hallucination"],
            "incomplete": row["Incomplete"],
            "acceptability": row["Acceptability"],
            "automatic_cider": float(mapping["CIDEr"]),
            "automatic_clipscore": float(mapping["CLIPScore"]),
        })
    if seen != set(key):
        raise ValueError("annotation/key coverage mismatch")

    captions_by_case = defaultdict(list)
    for row in caption_rows:
        captions_by_case[row["case_id"]].append(row)

    case_rows = []
    best_labels_by_case: dict[str, set[str]] = {}
    concern_labels_by_case: dict[str, set[str]] = {}
    confidence_cells_filled = 0
    for row in case_summary:
        case_id = str(row["Case ID"])
        if case_id not in captions_by_case:
            raise ValueError(f"unknown case summary row: {case_id}")
        best_labels = parse_label_set(row["Best caption"])
        concern_labels = parse_label_set(row["Most concerning label"])
        best_labels_by_case[case_id] = best_labels
        concern_labels_by_case[case_id] = concern_labels
        confidence_cells_filled += row["Confidence"] not in (None, "")
        label_to_k = {item["blind_label"]: item["npu_tiles"] for item in captions_by_case[case_id]}
        status_by_k = {item["npu_tiles"]: item["acceptability"] for item in captions_by_case[case_id]}
        best_ks = sorted(label_to_k[label] for label in best_labels)
        concern_ks = sorted(label_to_k[label] for label in concern_labels)
        case_rows.append({
            "case_id": case_id,
            "image_id": captions_by_case[case_id][0]["image_id"],
            "selection_stratum": captions_by_case[case_id][0]["selection_stratum"],
            "best_blind_labels": ",".join(sorted(best_labels)) or "None",
            "best_npu_tiles": ",".join(map(str, best_ks)) or "None",
            "best_set_size": len(best_ks),
            "most_concerning_blind_labels": ",".join(sorted(concern_labels)) or "None",
            "most_concerning_npu_tiles": ",".join(map(str, concern_ks)) or "None",
            "concern_set_size": len(concern_ks),
            "all_captions_acceptable_derived": all(item["acceptability"] == "Accept" for item in captions_by_case[case_id]),
            **{f"acceptability_k{k}": status_by_k[k] for k in ACTIONS},
        })

    for row in caption_rows:
        selected = best_labels_by_case[row["case_id"]]
        concerning = concern_labels_by_case[row["case_id"]]
        row["best_selected"] = row["blind_label"] in selected
        row["best_fractional_credit"] = (1 / len(selected)) if row["blind_label"] in selected else 0
        row["concern_selected"] = row["blind_label"] in concerning
        row["concern_fractional_credit"] = (1 / len(concerning)) if row["blind_label"] in concerning else 0

    summary_rows = []
    for stratum in ("all",) + STRATA:
        subset = caption_rows if stratum == "all" else [row for row in caption_rows if row["selection_stratum"] == stratum]
        for action in ACTIONS:
            rows = [row for row in subset if row["npu_tiles"] == action]
            accepts = Counter(row["acceptability"] for row in rows)
            hallucinations = Counter(row["hallucination"] for row in rows)
            incomplete = Counter(row["incomplete"] for row in rows)
            summary_rows.append({
                "selection_stratum": stratum,
                "npu_tiles": action,
                "captions": len(rows),
                "factual_mean": round(_mean([row["factual"] for row in rows]), 4),
                "coverage_mean": round(_mean([row["coverage"] for row in rows]), 4),
                "fluency_mean": round(_mean([row["fluency"] for row in rows]), 4),
                "accept": accepts["Accept"],
                "borderline": accepts["Borderline"],
                "reject": accepts["Reject"],
                "accept_rate": round(accepts["Accept"] / len(rows), 4),
                "hallucination_minor": hallucinations["Minor"],
                "hallucination_major": hallucinations["Major"],
                "hallucination_unsure": hallucinations["Unsure"],
                "incomplete_yes": incomplete["Yes"],
                "best_inclusion": sum(row["best_selected"] for row in rows),
                "best_fractional_credit": round(sum(row["best_fractional_credit"] for row in rows), 4),
                "concern_inclusion": sum(row["concern_selected"] for row in rows),
                "concern_fractional_credit": round(sum(row["concern_fractional_credit"] for row in rows), 4),
            })

    pairwise_rows = []
    for left_index, left in enumerate(ACTIONS):
        for right in ACTIONS[left_index + 1:]:
            for stratum in ("all",) + STRATA:
                cases = case_rows if stratum == "all" else [row for row in case_rows if row["selection_stratum"] == stratum]
                left_only = right_only = both = neither = 0
                for case in cases:
                    selected = {int(value) for value in case["best_npu_tiles"].split(",")} if case["best_npu_tiles"] != "None" else set()
                    state = (left in selected, right in selected)
                    if state == (True, False): left_only += 1
                    elif state == (False, True): right_only += 1
                    elif state == (True, True): both += 1
                    else: neither += 1
                pairwise_rows.append({
                    "selection_stratum": stratum,
                    "left_k": left,
                    "right_k": right,
                    "left_only_best": left_only,
                    "right_only_best": right_only,
                    "both_in_best_set": both,
                    "neither_in_best_set": neither,
                })

    automatic_alignment = {}
    for metric_field, name in (("automatic_cider", "CIDEr"), ("automatic_clipscore", "CLIPScore")):
        for stratum in ("all",) + STRATA:
            cases = case_rows if stratum == "all" else [row for row in case_rows if row["selection_stratum"] == stratum]
            aligned = 0
            evaluable = 0
            for case in cases:
                selected = {int(value) for value in case["best_npu_tiles"].split(",")} if case["best_npu_tiles"] != "None" else set()
                if not selected:
                    continue
                evaluable += 1
                rows = captions_by_case[case["case_id"]]
                maximum = max(row[metric_field] for row in rows)
                metric_best = {row["npu_tiles"] for row in rows if math.isclose(row[metric_field], maximum, rel_tol=0, abs_tol=1e-12)}
                aligned += bool(selected.intersection(metric_best))
            automatic_alignment[f"{name}_{stratum}"] = {"human_best_cases_evaluable": evaluable, "metric_top_intersects_human_best": aligned}

    integrity = {
        "workbook_sha256": sha256(workbook),
        "blinding_key_sha256": sha256(key_path),
        "selection_manifest_sha256": sha256(manifest_path),
        "caption_rows_complete": len(caption_rows),
        "case_rows_complete": len(case_rows),
        "cases_all_four_captions_acceptable": sum(row["all_captions_acceptable_derived"] for row in case_rows),
        "case_summary_all_acceptable_cells_filled": sum(row.get("All captions acceptable?") not in (None, "") for row in case_summary),
        "case_summary_confidence_cells_filled": confidence_cells_filled,
        "best_choice_confident_cases": 30 if confidence_source == "user-confirmed" else confidence_cells_filled,
        "best_choice_confidence_source": confidence_source,
        "annotation_design": "one blinded annotator; 10 random and 20 enriched diagnostic cases",
        "automatic_metric_alignment": automatic_alignment,
    }
    return {
        "caption_rows": caption_rows,
        "case_rows": case_rows,
        "summary_rows": summary_rows,
        "pairwise_rows": pairwise_rows,
        "integrity": integrity,
    }


def plot_summary(summary_rows: list[dict[str, object]], output_base: Path) -> None:
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = {(row["selection_stratum"], row["npu_tiles"]): row for row in summary_rows}
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), constrained_layout=True)
    x = np.arange(len(ACTIONS))
    colors = {"Accept": "#3A7D44", "Borderline": "#E3A322", "Reject": "#B73A3A"}
    for axis, stratum, title in (
        (axes[0], "random", "Random cases (10)"),
        (axes[1], "diagnostic", "Enriched diagnostic cases (20)"),
    ):
        if stratum == "diagnostic":
            rows = []
            for action in ACTIONS:
                first = by[("largest CIDEr decrease", action)]
                second = by[("CIDEr-CLIP disagreement", action)]
                rows.append({key: first[key] + second[key] for key in ("accept", "borderline", "reject")})
            denominator = 20
        else:
            rows = [by[(stratum, action)] for action in ACTIONS]
            denominator = 10
        bottom = np.zeros(len(ACTIONS))
        for category in ("accept", "borderline", "reject"):
            values = np.array([row[category] / denominator for row in rows])
            axis.bar(x, values, bottom=bottom, label=category.title(), color=colors[category.title()])
            bottom += values
        axis.set(title=title, xlabel="NPU vision tiles k", xticks=x, xticklabels=ACTIONS, ylim=(0, 1.05))
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes[0].set_ylabel("Caption acceptability share")
    axes[1].legend(fontsize=8, loc="lower left")

    all_rows = [by[("all", action)] for action in ACTIONS]
    width = 0.36
    axes[2].bar(x - width / 2, [row["best_fractional_credit"] for row in all_rows], width,
                label="Best-caption credit", color="#3465A4")
    axes[2].bar(x + width / 2, [row["concern_fractional_credit"] for row in all_rows], width,
                label="Most-concerning credit", color="#B73A3A")
    axes[2].set(title="Set-valued decisions (all 30)", xlabel="NPU vision tiles k",
                ylabel="Fractional case credit", xticks=x, xticklabels=ACTIONS)
    axes[2].legend(fontsize=8)
    fig.suptitle("P9 blinded human adjudication: one annotator", fontsize=13)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", required=True, type=Path)
    parser.add_argument("--blinding-key", required=True, type=Path)
    parser.add_argument("--selection-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--figure", required=True, type=Path)
    parser.add_argument("--best-choice-confidence-source", choices=("workbook", "user-confirmed"), default="workbook")
    args = parser.parse_args()
    result = analyze(args.workbook, args.blinding_key, args.selection_manifest, args.best_choice_confidence_source)
    write_csv(args.output_dir / "caption_ratings_mapped.csv", result["caption_rows"])
    write_csv(args.output_dir / "case_decisions_mapped.csv", result["case_rows"])
    write_csv(args.output_dir / "placement_summary.csv", result["summary_rows"])
    write_csv(args.output_dir / "pairwise_best_summary.csv", result["pairwise_rows"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis_metadata.json").write_text(json.dumps(result["integrity"], indent=2) + "\n", encoding="utf-8")
    plot_summary(result["summary_rows"], args.figure)


if __name__ == "__main__":
    main()
