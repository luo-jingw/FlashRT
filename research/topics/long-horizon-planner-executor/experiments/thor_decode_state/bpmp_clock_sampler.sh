#!/bin/bash
# Read-only sampler of the BPMP clock table (debugfs, needs root). Writes nothing outside OUT_DIR and changes no setting.
# Every INTERVAL_S: one line "unix_time clk=rate_hz ..." for every clock under /sys/kernel/debug/bpmp/debug/clk.
# usage: sudo bash bpmp_clock_sampler.sh OUT_DIR DURATION_S [INTERVAL_S]
set -euo pipefail
OUT=$1; DUR=$2; INT=${3:-0.5}
CLK=/sys/kernel/debug/bpmp/debug/clk
mkdir -p "$OUT"
ls "$CLK" > "$OUT/clock_names.txt"
END=$(( $(date +%s) + DUR ))
while [ "$(date +%s)" -lt "$END" ]; do
  line="$(date +%s.%N)"
  for c in $(cat "$OUT/clock_names.txt"); do
    [ -r "$CLK/$c/rate" ] && line="$line $c=$(cat "$CLK/$c/rate")"
  done
  echo "$line" >> "$OUT/clock_rates.log"
  sleep "$INT"
done
chown -R "${SUDO_USER:-root}" "$OUT"
