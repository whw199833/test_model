#!/usr/bin/env bash
# Long-running resumable upload of ~/hf_staging/cn-futures-tick to HF via the HK tunnel.
# Keeps the Mac awake, re-establishes the SSH SOCKS tunnel + pproxy, retries on failure.
#   nohup bash run_upload.sh >> ~/hf_staging/upload.log 2>&1 &
REPO_ROOT="/Users/haowenwang/Library/CloudStorage/OneDrive-个人/repo"
HERE="$REPO_ROOT/financial_foundation_model/src/data/hf_tick"
PROXY="$REPO_ROOT/financial_foundation_model/link/hk_proxy.sh"
PY=~/venvs/hfup/bin/python
export HTTPS_PROXY=http://127.0.0.1:8899 HTTP_PROXY=http://127.0.0.1:8899 HF_HUB_DISABLE_PROGRESS_BARS=1

ensure_net() {
  bash "$PROXY" status >/dev/null || bash "$PROXY" start
  pgrep -f "pproxy -l http://127.0.0.1:8899" >/dev/null || \
    (nohup ~/venvs/hfup/bin/pproxy -l http://127.0.0.1:8899 -r socks5://127.0.0.1:1080 >> /tmp/pproxy.log 2>&1 &)
  sleep 2
}

# watchdog: restart tunnel if it dies while uploading
( while true; do ensure_net >/dev/null 2>&1; sleep 30; done ) &
WD=$!
trap 'kill $WD 2>/dev/null' EXIT

for attempt in $(seq 1 50); do
  echo "=== attempt $attempt $(date '+%F %T')"
  ensure_net
  caffeinate -i "$PY" "$HERE/upload.py" --staging ~/hf_staging/cn-futures-tick \
      --token-file "$REPO_ROOT/token.json" --all --workers 4 --xet-batch 2 && { echo "=== DONE $(date '+%F %T')"; exit 0; }
  echo "=== failed (exit $?), retry in 60s"; sleep 60
done
echo "=== GAVE UP"; exit 1
