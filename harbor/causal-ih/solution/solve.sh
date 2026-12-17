#!/bin/bash
# Oracle: copy the frozen joint DAS reference artifacts (no training), as the proposal's Solution specifies.
set -euo pipefail
mkdir -p /workspace/submission
rm -rf /workspace/submission/artifacts
cp -r /solution/artifacts /workspace/submission/artifacts
cp /solution/method.md /workspace/submission/method.md
python -m causalih.validate_cli /workspace/submission
