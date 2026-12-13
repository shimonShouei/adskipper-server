# AdSkipper server (portable)

Everything the AdSkipper detector server needs, in one folder: the code, the trained model (`models/`),
the known-ad fingerprint library, the web app served at `/app/` (`app_web/`), the training features and labels
the nightly retrain uses (`feats/`, `data/labels/`, `reports/eval.json`), and start scripts.
Not included (fetched on first run): the Python packages (`requirements.txt`, CPU-only torch) and the
PANNs CNN14 checkpoint (~330 MB, Zenodo, checked by sha256).

## Run (Linux or WSL)

    cd ~/adskipper_server
    ./start.sh setup          # first time: .venv + checkpoint (a few minutes)
    ./run_all.sh              # server on :8765 (restarts on crash) + Tailscale Funnel supervision

Check: `curl -s localhost:8765/state` returns JSON with the three stations. Logs are in `logs/`.

Feedback taps (`POST /feedback`) are saved under `logs/feedback/`; the server retrains at about 03:15
(Israel time) when there are new taps, and only swaps the model if it scores no worse and does not cut more content.

## Public link (Tailscale Funnel)

    ./tailscale.sh up         # first time prints a login URL; open it and approve the device
    ./tailscale.sh funnel     # https://<hostname>.<tailnet>.ts.net -> http://127.0.0.1:8765

The hostname defaults to `adskipper-laptop` (`TS_HOSTNAME=... ./tailscale.sh up` to change). Funnel must be
allowed for the tailnet (Tailscale prints an approval link the first time).

## Start automatically (Windows + WSL)

    powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu\home\<user>\adskipper_server\install_autostart.ps1

Registers a per-user scheduled task that runs `run_all.sh` in WSL at logon and re-checks every 5 minutes.
Keep the PC awake while plugged in: Settings > System > Power > "When plugged in, put my device to sleep after: Never".

## Windows without WSL

`.\start.ps1 -Native` creates a Windows `.venv` and runs the server loop (needs Python 3.12 and ffmpeg on PATH);
publish it with the Tailscale Windows app: `tailscale funnel --bg 8765`.

## Moving it to another machine

1. Stop it here (`Unregister-ScheduledTask -TaskName 'AdSkipper server'`, then `wsl --shutdown`, or kill `run_all.sh`).
2. Copy this whole folder (you can skip `.venv/`, `bin/` and `panns_data/`; they are recreated). Keep `ts_state/`
   only if the new machine should take over the same Tailscale identity; otherwise delete it.
3. On the new machine: install Tailscale (or use `./tailscale.sh`), `TS_HOSTNAME=<name> ./tailscale.sh up`, then
   `./tailscale.sh funnel`. If you reuse the same hostname as the old node (remove the old one in the Tailscale
   admin console first), the public URL stays the same and the app follows it with no update.
4. `./start.sh setup` then `./run_all.sh` (or install the autostart for that OS).
