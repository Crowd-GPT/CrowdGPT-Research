#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
experiment_repo=$(realpath ../n2n_vs_relora)
mps_dir=$(mktemp -d /tmp/crowd-mps.XXXXXX)
export CUDA_MPS_PIPE_DIRECTORY="$mps_dir/pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_dir/log"
mkdir "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
python=${PYTHON:-python3}
base=$("$python" -c 'import sys; print(sys.base_prefix)')
nvidia-cuda-mps-control -d
poll_mps() {
    while true; do
        server=$(printf "get_server_list\n" | nvidia-cuda-mps-control)
        if [[ "$server" =~ ^[0-9]+$ ]]; then
            clients=$(printf 'get_client_list %s\n' "$server" | nvidia-cuda-mps-control)
            printf '%s server=%s clients=%s\n' "$(date -u +%FT%TZ)" "$server" "$(echo "$clients" | grep -c '^[0-9]')"
        fi
        sleep 1
    done
}
poll_mps > docker-mps-clients.log &
watcher=$!
cleanup() {
    kill "$watcher" 2>/dev/null || true
    printf "quit\n" | nvidia-cuda-mps-control
}
trap cleanup EXIT
for rate in 100 10; do
    "$python" docker_training.py host "$base" "$experiment_repo" "$CUDA_MPS_PIPE_DIRECTORY" "$rate"
done
