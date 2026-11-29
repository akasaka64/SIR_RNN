# Local-Only ClearML Server (`SIR_RNN`)

This directory provides a standalone, loopback-isolated ClearML Server stack for the Ubuntu workstation (`設計方針案.md` §9).

---

## 1. Local-Only Network & Privacy Posture

- **Loopback-only host bindings (`127.0.0.1`)**:
  - Web UI: `http://127.0.0.1:18080` (`127.0.0.1:18080:80`)
  - API Server: `http://127.0.0.1:18008` (`127.0.0.1:18008:8008`)
  - File Server: `http://127.0.0.1:18081` (`127.0.0.1:18081:8081`)
- **Zero LAN / WAN exposure**: Because Docker binds published sockets explicitly to `127.0.0.1`, ClearML ports are unreachable from external network interfaces even though Docker manipulates `iptables` `DOCKER` chains independently of `ufw`. Keep `ufw` default incoming policy set to `deny` as defense-in-depth (`sudo ufw status verbose`).
- **Isolated internal bridge network (`sir_rnn_clearml_net`)**: MongoDB (`27017`), Redis (`6379`), and Elasticsearch (`9200`) are **not** published to the host, preventing local port collisions with existing `cvat_*` containers (`8080`, `6379`, `6666`, `5432`, `8123`, `9000`, `3000`).
- **No external cloud transmission**: `sir_rnn.training.tracking.ExperimentTracker` explicitly pins ClearML endpoints to `AppConfig` (`http://127.0.0.1:18008` / `18080` / `18081`) so experimental data is never sent to `app.clear.ml`.
- **Automatic offline fallback**: Every training run always persists full metadata, epoch history, evaluation results, confusion matrices, and model checkpoints locally under `workspace/runs/<run_id>/` regardless of whether ClearML Server is running.

---

## 2. Host Prerequisites & Lifecycle Commands

Run the setup script from the repository root without arguments (or `--status`) to create persistent directories, check `vm.max_map_count`, and validate Compose syntax **without** downloading Docker images:

```bash
./docker/clearml/setup_clearml.sh --status
```

### Kernel Prerequisite (`vm.max_map_count`)
Elasticsearch requires `vm.max_map_count >= 262144`. If `setup_clearml.sh` reports a lower value, run:

```bash
sudo sysctl -w vm.max_map_count=262144
echo 'vm.max_map_count=262144' | sudo tee /etc/sysctl.d/99-clearml.conf
```

### Starting and Stopping ClearML Server
ClearML Server recommends at least 8 GB (ideally 16 GB) of free system RAM.

```bash
# Pull images (first run) and start containers in the background
./docker/clearml/setup_clearml.sh --up

# Verify health
curl -s http://127.0.0.1:18008/debug.ping

# Stop containers (preserves all data on RAID)
./docker/clearml/setup_clearml.sh --down
```

---

## 3. Credential Initialization

Once ClearML Server is running (`--up`):

1. Open `http://127.0.0.1:18080` in a browser on the Ubuntu PC (enter a local display name on first login).
2. Navigate to **Settings -> Workspace Configuration** (`http://127.0.0.1:18080/settings/workspace-configuration`) and click **Create new credentials**.
3. Configure credentials using **either** environment variables or `~/clearml.conf`:

### Option A: Environment Variables (recommended for service/shell scripts)
```bash
export CLEARML_API_ACCESS_KEY="<your-access-key>"
export CLEARML_API_SECRET_KEY="<your-secret-key>"
export SIR_RNN_CLEARML_WEB_URL="http://127.0.0.1:18080"
export SIR_RNN_CLEARML_API_URL="http://127.0.0.1:18008"
export SIR_RNN_CLEARML_FILES_URL="http://127.0.0.1:18081"
```

### Option B: `~/clearml.conf` (via `.venv/bin/clearml-init` or manual file)
```hocon
api {
    web_server: http://127.0.0.1:18080
    api_server: http://127.0.0.1:18008
    files_server: http://127.0.0.1:18081
    credentials {
        "access_key" = "<your-access-key>"
        "secret_key" = "<your-secret-key>"
    }
}
```

Restrict file permissions after saving credentials:
```bash
chmod 600 ~/clearml.conf
```

---

## 4. Persistent Storage & Backup

All ClearML Server state is stored on RAID outside the Git repository at:

```text
/home/iwadare/raid/08_SIR_RNN/clearml_data/
├── config/          # Optional ClearML server overrides (/opt/clearml/config)
├── elastic_7/       # Elasticsearch indices (metrics, events, logs)
├── fileserver/      # Uploaded model checkpoints & artifacts
├── logs/            # ClearML service logs
├── mongo_4/
│   ├── configdb/
│   └── db/          # Projects, tasks, parameters, users
└── redis/           # Session/cache state
```

To override the storage root, set `CLEARML_DATA_DIR=/custom/path` before invoking `./docker/clearml/setup_clearml.sh` or `docker compose`.

### Backup Procedure
1. Stop containers cleanly to flush MongoDB and Elasticsearch write-ahead logs:
   ```bash
   ./docker/clearml/setup_clearml.sh --down
   ```
2. Archive or `rsync` `/home/iwadare/raid/08_SIR_RNN/clearml_data/` alongside `workspace/` (`workspace/db/catalog.sqlite3`, `workspace/datasets/`, and `workspace/runs/`).
3. Restart ClearML Server if needed:
   ```bash
   ./docker/clearml/setup_clearml.sh --up
   ```
