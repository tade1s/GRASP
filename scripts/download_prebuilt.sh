#!/usr/bin/env bash
# Download the published PNG images, annotations, and construction metadata.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    echo 'Usage: bash scripts/download_prebuilt.sh [025|050|100|all]'
    echo 'Default: all. Extracts verified datasets into datasets/coco_<budget>/.'
}
if [[ $# -gt 1 ]]; then usage >&2; exit 2; fi
case "${1:-all}" in
    025|0.25) budgets=(025) ;;
    050|0.5|0.50) budgets=(050) ;;
    100|1|1.0) budgets=(100) ;;
    all) budgets=(025 050 100) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

base_url='https://github.com/tade1s/GRASP/releases/download/coco-prebuilt-v1'
mkdir -p datasets
staging=$(mktemp -d datasets/.download-XXXXXX)
trap 'rm -rf -- "$staging"' EXIT
curl --fail --location --retry 3 "$base_url/SHA256SUMS" \
    --output "$staging/SHA256SUMS"
for budget in "${budgets[@]}"; do
    destination="datasets/coco_$budget"
    if [[ -e "$destination" || -L "$destination" ]]; then
        echo "Preserving existing $destination; use a fresh directory to download again."
        continue
    fi
    archive="coco_$budget.tar.gz"
    curl --fail --location --retry 3 "$base_url/$archive" \
        --output "$staging/$archive"
    awk -v name="$archive" '$2 == name { print; found = 1 } END { if (!found) exit 1 }' \
        "$staging/SHA256SUMS" > "$staging/selected.sha256"
    (cd "$staging" && sha256sum --check selected.sha256)
    tar --extract --gzip --file "$staging/$archive" --directory "$staging" \
        --no-same-owner
    test -f "$staging/coco_$budget/annotations.json"
    test -d "$staging/coco_$budget/images"
    mv -T --no-clobber "$staging/coco_$budget" "$destination"
    rm -- "$staging/$archive"
    echo "Ready: $destination"
done
