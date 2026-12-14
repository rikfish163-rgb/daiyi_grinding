#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest discover -s tests -v
verification_dir="$(mktemp -d runs/enterprise_offline_20261123/verification-XXXXXXXX)"
for scenario in mixed normal; do
    .venv/bin/daiyi-workstation --mode clearance --seed 7007 --case "$scenario" \
        --perception-only --realtime-factor 0 --output "$verification_dir/$scenario" \
        > "$verification_dir/$scenario.log"
done
.venv/bin/python - "$verification_dir" <<'PY'
import json, sys
from pathlib import Path
directory = Path(sys.argv[1])
for case, expected in [('mixed', 8), ('normal', 0)]:
    status = json.loads((directory / case / 'status.json').read_text())
    result = json.loads((directory / case / 'result.json').read_text())
    assert status['stage'] == 'complete', status
    assert result['scene'] == 'workstation' and not result['robot_executed'], result
    assert result['path_count'] == expected, result
    assert result['perception']['detected_defect_signals'] == (4 if case == 'mixed' else 0), result
    print(case, 'path_count =', result['path_count'])
print('Perception and entry-point verification passed:', directory)
PY
