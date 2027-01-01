#!/usr/bin/env bash
# Create one pinned environment per package in .bench-envs/, from the repository root.
# Needs uv (https://docs.astral.sh/uv/) and a Rust toolchain.
set -euo pipefail
cd "$(dirname "$0")/.."
ENVS=.bench-envs
rm -f "$ENVS/complete"

create() { # name, Python version, requirements file
  uv venv --quiet --clear --python "$2" "$ENVS/$1"
  uv pip install --quiet --python "$ENVS/$1" -r "$3"
}

for package in boxmot trackers supervision; do
  create "$package" 3.12 "benchmarks/envs/$package.txt"
done
create tracky 3.13 benchmarks/envs/tracky.txt
uv pip install --quiet --python "$ENVS/tracky" --no-deps --reinstall .  # release build
create trackeval 3.11 benchmarks/envs/trackeval.txt
touch "$ENVS/complete"  # reproduce.sh runs this script again without it
echo "Environments are in $ENVS/"
