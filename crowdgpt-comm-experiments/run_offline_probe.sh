#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
trap 'rc=$?; printf "%s\n" "$rc" > offline-probe.exit' EXIT
for (( attempt=0; attempt<240; attempt++ )); do
    if [[ -s training.exit ]]; then break; fi
    sleep 2
done
test "$(cat training.exit)" = 0
export PYTHONPATH="$PWD/../n2n_vs_relora${PYTHONPATH:+:$PYTHONPATH}"
python=${PYTHON:-python3}
"$python" codec_compare.py > codec-compare.jsonl
"$python" -u offline_round_probe.py > offline-round-probe.jsonl
