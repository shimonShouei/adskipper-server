#!/usr/bin/env bash
# Step-2 local verification, no Docker. Starts the PATCHED server on an alternate port with a scratch ADSKIPPER_DATA_DIR,
# checks /healthz /readyz /v2/state, proves v1 /state is structurally unchanged vs the LIVE server, runs compare_state.py
# for a few minutes, then stops ONLY the process it started. Never touches the live server or any data dir except a mktemp dir.
#
#   cd <patched tree>; PY=<python with the server's deps> LIVE=http://127.0.0.1:8765 CKPT=<Cnn14 .pth> tools/step2_alt_port_test.sh
# Env: PY (default python3)  PORT (8799)  LIVE (http://127.0.0.1:8765)  CKPT (required)  SHADOW_MIN (3)  KEEP=1 keeps the temp dir
set -u
PY="${PY:-python3}"; PORT="${PORT:-8799}"; LIVE="${LIVE:-http://127.0.0.1:8765}"; SHADOW_MIN="${SHADOW_MIN:-3}"
: "${CKPT:?set CKPT to the Cnn14_mAP=0.431.pth path}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"; cd "$HERE"
fail=0; ok()  { echo "PASS  $*"; }; bad() { echo "FAIL  $*"; fail=1; }
if curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/healthz"; then echo "port $PORT already in use - refusing"; exit 2; fi
curl -s -m 5 -o /dev/null "$LIVE/state" || { echo "live server $LIVE/state not answering - nothing to compare with"; exit 2; }

$PY -m py_compile common.py detector.py retrain.py server.py health.py tools/compare_state.py tools/v1_shape_check.py && ok "py_compile" || bad "py_compile"

DATA="$(mktemp -d /tmp/adskipper_s2_XXXXXX)"
LOGF="$DATA/server.out"
HOME="$HERE/.home" ADSKIPPER_DATA_DIR="$DATA" ADSKIPPER_PANNS_CKPT="$CKPT" TORCH_NUM_THREADS=2 TZ=Asia/Jerusalem \
  nohup nice -n 10 $PY server.py --port "$PORT" > "$LOGF" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null; sleep 1; [ "${KEEP:-0}" = 1 ] || rm -rf "$DATA"; echo "scratch server $SPID stopped"' EXIT

for i in $(seq 1 90); do curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/healthz" && break; sleep 2; done
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT$1"; }
[ "$(code /healthz)" = 200 ] && ok "/healthz 200" || bad "/healthz $(code /healthz)"
for i in $(seq 1 60); do [ "$(code /readyz)" = 200 ] && break; sleep 3; done
[ "$(code /readyz)" = 200 ] && ok "/readyz 200 (>=1 fresh station)" || bad "/readyz $(code /readyz)"
curl -s -m 5 "http://127.0.0.1:$PORT/readyz" | cut -c1-400; echo
V2="$(curl -s -m 5 "http://127.0.0.1:$PORT/v2/state")"; echo "$V2" | cut -c1-400
echo "$V2" | $PY -c "
import json,sys
d=json.load(sys.stdin); assert d['schema']==2 and set(d['stations'])=={'103fm','glz','kan_bet'}, d.keys()
for s,v in d['stations'].items(): assert v['status'] in ('ad','content','unknown') and 'since' in v and 'p' in v and 'audio_age_s' in v, (s,v)
print('v2 schema OK')" && ok "/v2/state schema 2, 3 stations, status in ad|content|unknown" || bad "/v2/state schema"
$PY tools/v1_shape_check.py "$LIVE/state" "http://127.0.0.1:$PORT/state" && ok "v1 /state structure unchanged vs live" || bad "v1 /state differs from live"
echo "--- shadow compare for ${SHADOW_MIN} min (live v1 vs patched v2); info only, the 98% gate is for step 6"
$PY -I tools/compare_state.py --a "$LIVE/state" --b "http://127.0.0.1:$PORT/v2/state" --hours "$($PY -c "print($SHADOW_MIN/60)")" --out "$DATA/shadow.csv" | tail -5
grep -c Traceback "$LOGF" | sed 's/^/tracebacks in server log: /'
[ "$fail" = 0 ] && echo "STEP-2 LOCAL CHECK: PASS" || echo "STEP-2 LOCAL CHECK: FAIL (see above)"
exit $fail
