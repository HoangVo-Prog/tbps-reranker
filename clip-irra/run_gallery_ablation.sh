#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CONFIGURATIONS=("A" "B" "C" "D" "A,B" "A,B,C" "A,B,C,D")
for components in "${CONFIGURATIONS[@]}"; do
    COMPONENTS="$components" EXPERIMENT_NAME="clip_gallery_${components//,/}" bash run_gallery.sh "$@"
done
