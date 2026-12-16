#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
trap 'rc=$?; printf "%s\n" "$rc" > training.exit' EXIT
export PYTHONPATH="$PWD/../n2n_vs_relora${PYTHONPATH:+:$PYTHONPATH}"
python=${PYTHON:-python3}
if [[ $# -gt 0 ]]; then
    while ps -p "$1" -o stat= | awk '$1 !~ /^Z/ {found=1} END {exit !found}'; do
        sleep 5
    done
fi
if [[ ! -s long12-17-fixed.pt || ! -s long12-42-fixed.pt ]]; then
    "$python" -u prepare_inputs.py >> input-training.log
fi
bash run_docker_training.sh > docker-training.jsonl 2>docker-training.stderr || printf '%s\n' "$?" > docker-training.exit
"$python" -u learning_bench.py > learning.jsonl
"$python" codec_bench.py > codec.jsonl
