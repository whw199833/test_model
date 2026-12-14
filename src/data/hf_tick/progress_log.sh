#!/usr/bin/env bash
# Writes one human-readable progress line every INTERVAL seconds for the HF tick upload.
#   nohup bash progress_log.sh > /dev/null 2>&1 &      then: tail -f <repo>/financial_foundation_model/upload_progress.log
SRC_LOG=~/hf_staging/upload.log
OUT="/Users/haowenwang/Library/CloudStorage/OneDrive-个人/repo/financial_foundation_model/upload_progress.log"
INTERVAL=${INTERVAL:-30}
TOTAL_GB=286.5
hk_tx() { ssh -o BatchMode=yes -o ConnectTimeout=10 siesta-edge 'cat /sys/class/net/eth0/statistics/tx_bytes' 2>/dev/null | tr -dc 0-9; }

start_tx=$(hk_tx); start_t=$(date +%s); prev_tx=$start_tx; prev_t=$start_t
printf "%-19s | %-34s | %-28s | %-22s | %-9s | %-11s | %s\n" "time" "hashed" "pre-uploaded (done files)" "committed" "speed" "sent~ (HK)" "ETA" >> "$OUT"
while true; do
  sleep "$INTERVAL"
  now=$(date +%s); tx=$(hk_tx)
  line=$(grep "Files:" "$SRC_LOG" | tail -1 | sed 's/\x1b\[[0-9;]*[A-Za-z]//g')
  hashed=$(sed -E 's/.*hashed ([^|]*)\|.*/\1/' <<<"$line" | xargs)
  pre=$(sed -E 's/.*pre-uploaded: ([^|]*)\|.*/\1/' <<<"$line" | xargs)
  com=$(sed -E 's/.*committed: ([^|]*)\|.*/\1/' <<<"$line" | xargs)
  if [ -n "$tx" ] && [ -n "$prev_tx" ]; then
    read speed sent eta < <(python3 -c "
dt=max($now-$prev_t,1); rate=($tx-$prev_tx)/dt/1e6; sent=($tx-$start_tx)/1e9
avg=sent*1e3/max($now-$start_t,1); rem=max($TOTAL_GB-sent,0)
eta=rem*1e3/avg/3600 if avg>0.05 else float('nan')
print(f'{rate:.1f}MB/s', f'{sent:.1f}GB', 'n/a' if eta!=eta else f'{eta:.1f}h')")
    prev_tx=$tx; prev_t=$now
  else speed="?"; sent="?"; eta="?"; fi
  printf "%-19s | %-34s | %-28s | %-22s | %-9s | %-11s | %s\n" "$(date '+%F %T')" "$hashed" "$pre" "$com" "$speed" "$sent" "$eta" >> "$OUT"
  if grep -qE "=== DONE|GAVE UP" "$SRC_LOG"; then grep -E "=== DONE|GAVE UP" "$SRC_LOG" | tail -1 >> "$OUT"; exit 0; fi
  grep -E "=== failed|=== attempt" "$SRC_LOG" | tail -1 | grep -q failed && echo "$(date '+%F %T') !! $(grep -E '=== failed' "$SRC_LOG" | tail -1)" >> "$OUT"
done
