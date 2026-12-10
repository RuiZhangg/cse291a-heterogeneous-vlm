#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/project-03"
export TMPDIR="$PROJECT_ROOT/cache/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$PROJECT_ROOT/cache"
export PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
mkdir -p "$TMPDIR" "$PROJECT_ROOT/data/quality/coco/annotations" \
    "$PROJECT_ROOT/data/quality/coco/val2017_sample" \
    "$PROJECT_ROOT/configs/phase2/p9_quality" \
    "$PROJECT_ROOT/results/phase2/p9_quality/preflight"

cd "$PROJECT_ROOT"
source envs/openvino/bin/activate

ANNOTATION_ZIP="$TMPDIR/annotations_trainval2017.zip"
ANNOTATION_URL="https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CAPTIONS_JSON="$PROJECT_ROOT/data/quality/coco/annotations/captions_val2017.json"
INSTANCES_JSON="$PROJECT_ROOT/data/quality/coco/annotations/instances_val2017.json"
SAMPLE_MANIFEST="$PROJECT_ROOT/configs/phase2/p9_quality/coco_sample.tsv"
IMAGE_DIR="$PROJECT_ROOT/data/quality/coco/val2017_sample"
TRACE="$PROJECT_ROOT/configs/phase2/p9_quality/periodic_100.csv"

if [[ ! -f "$ANNOTATION_ZIP" ]]; then
    curl --fail --location --retry 3 --output "$ANNOTATION_ZIP.part" "$ANNOTATION_URL"
    mv "$ANNOTATION_ZIP.part" "$ANNOTATION_ZIP"
fi
unzip -j -o "$ANNOTATION_ZIP" annotations/captions_val2017.json -d "$(dirname "$CAPTIONS_JSON")"
unzip -j -o "$ANNOTATION_ZIP" annotations/instances_val2017.json -d "$(dirname "$INSTANCES_JSON")"
sha256sum "$ANNOTATION_ZIP" "$CAPTIONS_JSON" "$INSTANCES_JSON" \
    > "$PROJECT_ROOT/data/quality/coco/annotation_checksums.sha256"

candidate="$TMPDIR/p9-coco-sample-candidate.tsv"
env PYTHONPATH=src python -m phase2.p9_quality_closure sample-coco \
    --captions-json "$CAPTIONS_JSON" --out "$candidate"
if [[ -f "$SAMPLE_MANIFEST" ]]; then
    cmp "$candidate" "$SAMPLE_MANIFEST"
else
    cp "$candidate" "$SAMPLE_MANIFEST"
fi

tail -n +2 "$SAMPLE_MANIFEST" | while IFS=$'\t' read -r \
    selection_index image_id file_name coco_url width height reference_count references_json selection_seed captions_json_sha256; do
    destination="$IMAGE_DIR/$file_name"
    if [[ ! -f "$destination" ]]; then
        partial="$TMPDIR/p9-$file_name.part"
        curl --fail --location --retry 3 --output "$partial" "$coco_url"
        mv "$partial" "$destination"
    fi
done

env PYTHONPATH=src python -m phase2.p9_quality_closure audit-images \
    --manifest "$SAMPLE_MANIFEST" --image-dir "$IMAGE_DIR" \
    --out "$PROJECT_ROOT/data/quality/coco/image_audit.json"

if [[ ! -f "$TRACE" ]]; then
    env PYTHONPATH=src python -m phase2.p9_quality_closure make-trace --out "$TRACE"
fi

env PYTHONPATH=src python -m phase2.p9_quality_closure extract-existing \
    --p2-root "$(sed -n '1p' runs/phase2_p2_offload_latest.txt)" \
    --out "$PROJECT_ROOT/results/phase2/p9_quality/preflight/existing_captions.csv"

echo "P9 COCO preparation complete"
echo "manifest=$SAMPLE_MANIFEST"
echo "images=$IMAGE_DIR"
echo "trace=$TRACE"
