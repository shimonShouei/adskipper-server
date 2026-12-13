#!/usr/bin/env bash
# Build and deploy the current git HEAD; wait for /readyz; roll back automatically if it never gets ready.
#   deploy.sh              deploy latest commit
#   deploy.sh --rollback   go back to the previously deployed image
#   FORCE=1 deploy.sh      skip the readiness gate entirely (emergencies only)
# /readyz passes with >= 1 fresh station, so one station's own outage doesn't roll back a good build.
# The deploy prints which stations are degraded so you can judge.
set -euo pipefail

APP_DIR=/opt/adskipper
SRC="$APP_DIR/src"
ENV_FILE="$APP_DIR/.env"
READY_URL=http://127.0.0.1:8765/readyz
READY_TIMEOUT_S=300   # model load + 3 stream connects + smoothing warm-up

cd "$APP_DIR"
current_tag() { grep -E '^TAG=' "$ENV_FILE" | cut -d= -f2; }
set_tag()     { sed -i "s/^TAG=.*/TAG=$1/" "$ENV_FILE"; }
up()          { docker compose up -d --remove-orphans; }

wait_ready() {
  local deadline=$(( $(date +%s) + READY_TIMEOUT_S ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if curl -fsS --max-time 4 "$READY_URL" >/dev/null 2>&1; then return 0; fi
    sleep 5
  done
  return 1
}

if [ "${1:-}" = "--rollback" ]; then
  prev=$(cat "$APP_DIR/.previous_tag")
  echo "rolling back: $(current_tag) -> $prev"
  set_tag "$prev"; up
  wait_ready && echo "OK: $prev is ready" || { echo "WARNING: $prev not ready either" >&2; exit 1; }
  exit 0
fi

git -C "$SRC" pull --ff-only
new_tag=$(git -C "$SRC" rev-parse --short HEAD)
old_tag=$(current_tag)

echo "building adskipper:$new_tag"
docker build -t "adskipper:$new_tag" "$SRC"

echo "deploying $old_tag -> $new_tag"
set_tag "$new_tag"; up

if [ "${FORCE:-0}" = "1" ] || wait_ready; then
  [ "$old_tag" != "$new_tag" ] && echo "$old_tag" > "$APP_DIR/.previous_tag"   # redeploying the same commit must not overwrite the rollback target
  echo "OK: $new_tag is ready"
  curl -fsS --max-time 4 "$READY_URL" 2>/dev/null \
    | python3 -c "import json,sys; d=json.load(sys.stdin)['degraded']; print('degraded stations:', d or 'none')" || true
  # keep the last 5 images for rollbacks
  docker images adskipper --format '{{.Tag}}' | tail -n +6 | xargs -r -I{} docker rmi "adskipper:{}" || true
  exit 0
fi

echo "NOT READY after ${READY_TIMEOUT_S}s -> rolling back to $old_tag" >&2
docker compose logs --tail=80 detector >&2 || true
if docker image inspect "adskipper:$old_tag" >/dev/null 2>&1; then
  set_tag "$old_tag"; up
else
  echo "no previous image ($old_tag) to roll back to; leaving $new_tag running" >&2
fi
exit 1
