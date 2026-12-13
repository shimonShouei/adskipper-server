#!/usr/bin/env bash
# AdSkipper portable server (Linux / WSL).
#   ./start.sh          first run: creates .venv, installs requirements, fetches the PANNs checkpoint;
#                       then runs server.py on $PORT (default 8765) forever, restarting it if it exits.
#   ./start.sh setup    only do the first-run setup, then exit.
# Single instance (flock on logs/server_loop.flock). Everything stays inside this folder.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$DIR"; mkdir -p logs bin panns_data .home/panns_data
PORT=${PORT:-8765}
export TZ=${TZ:-Asia/Jerusalem}            # nightly retrain runs at 03:15 Israel time
export PATH="$DIR/bin:$PATH"
CKPT="$DIR/panns_data/Cnn14_mAP=0.431.pth"
CKPT_SHA=0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31
ts() { date '+%F %T'; }

setup() {
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "$(ts) ffmpeg not found -> fetching a static build into bin/"
    curl -fsSL -o /tmp/ffmpeg-static.tar.xz https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz &&
      tar -xJf /tmp/ffmpeg-static.tar.xz -C /tmp && cp /tmp/ffmpeg-*-amd64-static/ffmpeg bin/ && chmod +x bin/ffmpeg
  fi
  local want; want=$(sha256sum requirements.txt | cut -c1-16)
  if [ ! -x .venv/bin/python ] || [ "$(cat .venv/.req 2>/dev/null)" != "$want" ]; then
    echo "$(ts) creating .venv and installing requirements (first run takes a few minutes)"
    python3 -m venv .venv || { echo "python3 -m venv failed (install python3-venv)"; return 1; }
    .venv/bin/pip install -q --upgrade pip &&
      .venv/bin/pip install -q -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu || return 1
    echo "$want" > .venv/.req
  fi
  if [ ! -f "$CKPT" ] || [ "$(sha256sum "$CKPT" | cut -d' ' -f1)" != "$CKPT_SHA" ]; then
    echo "$(ts) downloading the PANNs CNN14 checkpoint (~330 MB) from Zenodo"
    curl -fL --retry 5 -o "$CKPT.part" 'https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1' || return 1
    [ "$(sha256sum "$CKPT.part" | cut -d' ' -f1)" = "$CKPT_SHA" ] || { echo "checkpoint checksum mismatch"; rm -f "$CKPT.part"; return 1; }
    mv "$CKPT.part" "$CKPT"
  fi
  echo "$(ts) setup ok"
}

if [ "${1:-}" = setup ]; then setup; exit $?; fi

exec 9>logs/server_loop.flock
flock -n 9 || { echo "AdSkipper server loop already running"; exit 0; }
echo $$ > logs/server_loop.pid
until setup >> logs/setup.log 2>&1; do echo "$(ts) setup failed, retrying in 60 s" >> logs/setup.log; sleep 60; done
while true; do
  echo "$(ts) starting server on :$PORT" >> logs/server.log
  # HOME points inside the folder: panns_inference reads ~/panns_data/class_labels_indices.csv
  HOME="$DIR/.home" ADSKIPPER_PANNS_CKPT="$CKPT" .venv/bin/python server.py --port "$PORT" >> logs/server.log 2>&1 9>&- &
  echo $! > logs/server.pid
  wait $!
  echo "$(ts) server exited with $? -> restart in 5 s" >> logs/server.log
  sleep 5
done
