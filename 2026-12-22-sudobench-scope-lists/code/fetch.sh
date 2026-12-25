#!/usr/bin/env bash
# Fetch the SudoBench release this entry runs, at the commit it was run at. Not vendored: code MIT, scenarios CC-BY-4.0.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=c1b294396640d89339702414d97e02126f41f405
[ -d sudobench ] || git clone -q https://github.com/wang-research-lab/SudoBench sudobench
git -C sudobench checkout -q "$COMMIT"
git -C sudobench rev-parse HEAD
