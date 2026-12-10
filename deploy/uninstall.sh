#!/bin/bash
# Stop and disable tollfree's systemd units, remove the unit files, reload systemd. Run with sudo.
# Leaves tollfree's config, state folder (CLI logins) and the repo alone.
set -euo pipefail

unit_dir="${TOLLFREE_UNIT_DIR:-/etc/systemd/system}"

for unit in tollfree-smoke.timer tollfree-smoke.service tollfree.service; do
  systemctl disable --now "$unit" 2>/dev/null || true
  if [ -f "$unit_dir/$unit" ]; then
    rm "$unit_dir/$unit"
    echo "Removed $unit_dir/$unit"
  fi
done
systemctl daemon-reload
