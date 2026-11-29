#!/usr/bin/env bash
# Setup and lifecycle helper for the local-only ClearML Server stack.
# Default mode prepares data directories, verifies host prerequisites and compose
# syntax, and reports current status WITHOUT pulling images or starting containers.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.clearml.yml"

export CLEARML_DATA_DIR="${CLEARML_DATA_DIR:-/home/iwadare/raid/08_SIR_RNN/clearml_data}"
CLEARML_WEB_URL="${SIR_RNN_CLEARML_WEB_URL:-http://127.0.0.1:18080}"
CLEARML_API_URL="${SIR_RNN_CLEARML_API_URL:-http://127.0.0.1:18008}"
CLEARML_FILES_URL="${SIR_RNN_CLEARML_FILES_URL:-http://127.0.0.1:18081}"

REQUIRED_SUBDIRS=(
    "elastic_7"
    "mongo_4/db"
    "mongo_4/configdb"
    "redis"
    "fileserver"
    "logs"
    "config"
)

MIN_VM_MAX_MAP_COUNT=262144
ACTION="status"

usage() {
    cat <<EOF
Usage: $(basename "$0") [--status | --up | --down | --help]

Options:
  --status   Prepare directories, validate compose config & sysctl, and show status (default; does NOT pull images)
  --up       Prepare directories, validate prerequisites, and start local ClearML Server (docker compose up -d)
  --down     Stop local ClearML Server containers while preserving ${CLEARML_DATA_DIR}
  -h, --help Show this help message

Environment overrides:
  CLEARML_DATA_DIR   Persistent volume root (default: /home/iwadare/raid/08_SIR_RNN/clearml_data)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --status)
            ACTION="status"
            shift
            ;;
        --up)
            ACTION="up"
            shift
            ;;
        --down)
            ACTION="down"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

ensure_data_dirs() {
    echo "==> Ensuring persistent ClearML volume directories under: ${CLEARML_DATA_DIR}"
    for sub in "${REQUIRED_SUBDIRS[@]}"; do
        mkdir -p "${CLEARML_DATA_DIR}/${sub}"
    done
    echo "    [OK] Created/verified: ${REQUIRED_SUBDIRS[*]}"
}

check_vm_max_map_count() {
    local current_val=0
    if command -v sysctl >/dev/null 2>&1; then
        current_val="$(sysctl -n vm.max_map_count 2>/dev/null || echo 0)"
    elif [[ -r /proc/sys/vm/max_map_count ]]; then
        current_val="$(cat /proc/sys/vm/max_map_count)"
    fi

    if [[ "${current_val}" -lt "${MIN_VM_MAX_MAP_COUNT}" ]]; then
        echo "    [WARN] vm.max_map_count=${current_val} (< ${MIN_VM_MAX_MAP_COUNT} required by Elasticsearch)."
        echo "           Run the following commands manually before starting ClearML:"
        echo "             sudo sysctl -w vm.max_map_count=262144"
        echo "             echo 'vm.max_map_count=262144' | sudo tee /etc/sysctl.d/99-clearml.conf"
        return 1
    else
        echo "    [OK] vm.max_map_count=${current_val} (>= ${MIN_VM_MAX_MAP_COUNT})"
        return 0
    fi
}

validate_compose_config() {
    echo "==> Validating Docker Compose configuration: ${COMPOSE_FILE}"
    if ! command -v docker >/dev/null 2>&1; then
        echo "    [ERROR] 'docker' CLI not found on PATH." >&2
        return 1
    fi
    docker compose -f "${COMPOSE_FILE}" config >/dev/null
    echo "    [OK] docker compose config is valid (loopback-only ports: 127.0.0.1:18080/18008/18081)"
}

print_runtime_status() {
    echo "==> ClearML Local Server Status"
    docker compose -f "${COMPOSE_FILE}" ps || true

    if command -v curl >/dev/null 2>&1 && curl -fsS --max-time 2 "${CLEARML_API_URL}/debug.ping" >/dev/null 2>&1; then
        echo "    [ONLINE] ClearML API responded at ${CLEARML_API_URL}/debug.ping"
    else
        echo "    [OFFLINE] ClearML API is not currently running at ${CLEARML_API_URL}/debug.ping"
        echo "              (SIR_RNN ExperimentTracker will automatically persist runs locally under workspace/runs/)"
    fi
}

print_next_steps() {
    cat <<EOF

==> Local Endpoints (bound strictly to 127.0.0.1)
    Web UI     : ${CLEARML_WEB_URL}
    API Server : ${CLEARML_API_URL}
    Fileserver : ${CLEARML_FILES_URL}
    Data Root  : ${CLEARML_DATA_DIR}

==> Quick Start Instructions
  1. Start ClearML Server (pulls images on first run):
       ./docker/clearml/setup_clearml.sh --up
  2. Open ${CLEARML_WEB_URL}/settings/workspace-configuration in a local browser
     and click "Create new credentials".
  3. Configure credentials via ~/clearml.conf (.venv/bin/clearml-init) OR env vars:
       export CLEARML_API_ACCESS_KEY="<your-access-key>"
       export CLEARML_API_SECRET_KEY="<your-secret-key>"
  4. Stop ClearML Server when not needed:
       ./docker/clearml/setup_clearml.sh --down
EOF
}

case "${ACTION}" in
    status)
        ensure_data_dirs
        echo "==> Checking host kernel parameters"
        check_vm_max_map_count || true
        validate_compose_config
        print_runtime_status
        print_next_steps
        ;;
    up)
        ensure_data_dirs
        echo "==> Checking host kernel parameters"
        if ! check_vm_max_map_count; then
            echo "[ERROR] Aborting --up because vm.max_map_count is below ${MIN_VM_MAX_MAP_COUNT}." >&2
            exit 1
        fi
        validate_compose_config
        echo "==> Starting local ClearML Server containers..."
        docker compose -f "${COMPOSE_FILE}" up -d
        print_runtime_status
        print_next_steps
        ;;
    down)
        validate_compose_config
        echo "==> Stopping local ClearML Server containers (data preserved in ${CLEARML_DATA_DIR})..."
        docker compose -f "${COMPOSE_FILE}" down
        ;;
esac
