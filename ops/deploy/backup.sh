#!/usr/bin/env bash
# Nightly offsite backup of /opt/adskipper/data with restic. Run by adskipper-backup.timer at 04:00.
set -euo pipefail

APP_DIR=/opt/adskipper
DATA="$APP_DIR/data"
set -a; . "$APP_DIR/backup.env"; set +a

ping_hc() { [ -n "${HC_BACKUP_URL:-}" ] && curl -fsS -m 10 --retry 3 "$HC_BACKUP_URL$1" >/dev/null || true; }
trap 'ping_hc /fail' ERR
ping_hc /start

# Consistent copies of any SQLite databases (a plain file copy of a live DB can be torn).
SNAP="$APP_DIR/.sqlite-snapshots"
rm -rf "$SNAP"; mkdir -p "$SNAP"
find "$DATA" -type f \( -name '*.db' -o -name '*.sqlite' -o -name '*.sqlite3' \) -print0 |
  while IFS= read -r -d '' db; do
    rel="${db#"$DATA"/}"
    mkdir -p "$SNAP/$(dirname "$rel")"
    sqlite3 "$db" ".backup '$SNAP/$rel'"
  done

restic backup --tag nightly \
  --exclude '*.db' --exclude '*.sqlite' --exclude '*.sqlite3' --exclude '*.db-wal' --exclude '*.db-shm' \
  --exclude "$DATA/logs/clips" --exclude "$DATA/logs/p_*.csv" --exclude "$DATA/logs/e2e_test" \
  "$DATA" "$SNAP" "$APP_DIR/.env"

restic forget --tag nightly --keep-daily 14 --keep-weekly 8 --keep-monthly 6 --prune
# Spot-check 5% of the stored data each night.
restic check --read-data-subset=5%

ping_hc ""
