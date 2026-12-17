#!/bin/bash
# Read-only sampler of the BPMP EMC / DRAM thermal state (debugfs, needs root). Reads only; writes nothing under
# debugfs (dram_temp_override is never touched) and changes no setting.
# Once: dram_info, dram_strap, the EMC table directory listing. Every INTERVAL_S: one line
# "unix_time dram_temp_range=... over_temp_state=... mc_all_avg_activity=... mc_all_last_prd_activity=..."
# usage: sudo bash emc_state_sampler.sh OUT_DIR DURATION_S [INTERVAL_S]
set -euo pipefail
OUT=$1; DUR=$2; INT=${3:-0.5}
D=/sys/kernel/debug/bpmp/debug
mkdir -p "$OUT"
{ echo "== dram_info"; cat "$D/emc/dram_info"; echo "== dram_strap"; cat "$D/emc/dram_strap";
  echo "== tables"; ls "$D/emc/tables" "$D/emc/tables"/*; } > "$OUT/emc_static.txt" 2>&1
ACT_AVG=$(find "$D" -name mc_all_avg_activity | head -1)
ACT_LAST=$(find "$D" -name mc_all_last_prd_activity | head -1)
echo "$ACT_AVG $ACT_LAST" >> "$OUT/emc_static.txt"
END=$(( $(date +%s) + DUR ))
while [ "$(date +%s)" -lt "$END" ]; do
  echo "$(date +%s.%N) dram_temp_range=$(cat $D/emc/dram_temp_range | tr '\n' ' ' | tr -s ' ' '_') \
over_temp_state=$(cat $D/emc/over_temp_state | tr '\n' ' ' | tr -s ' ' '_') \
mc_all_avg_activity=$(cat $ACT_AVG) mc_all_last_prd_activity=$(cat $ACT_LAST)" >> "$OUT/emc_state.log"
  sleep "$INT"
done
chown -R "${SUDO_USER:-root}" "$OUT"
