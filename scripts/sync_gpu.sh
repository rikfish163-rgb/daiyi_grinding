#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
if [[ -f .gpu.env ]]; then
    source .gpu.env
fi
: "${DAIYI_GPU_SSH:?Set DAIYI_GPU_SSH or copy gpu.env.example to .gpu.env}"
: "${DAIYI_GPU_PROJECT:?Set DAIYI_GPU_PROJECT in .gpu.env}"
if [[ $# -ne 1 || $1 != push-code ]]; then
    echo 'Usage: bash scripts/sync_gpu.sh push-code' >&2
    exit 2
fi
command -v rsync >/dev/null
sync_options=(-av --protect-args --mkpath)
if [[ "${DAIYI_SYNC_DRY_RUN:-0}" == 1 ]]; then
    sync_options+=(--dry-run)
fi
rsync "${sync_options[@]}" --include='*/' --include='*.py' --exclude='*' --prune-empty-dirs \
    src/daiyi_grinding/ "${DAIYI_GPU_SSH}:${DAIYI_GPU_PROJECT}/src/daiyi_grinding/"
rsync "${sync_options[@]}" pyproject.toml requirements.lock.txt README.md HANDOFF.md \
    "${DAIYI_GPU_SSH}:${DAIYI_GPU_PROJECT}/"
