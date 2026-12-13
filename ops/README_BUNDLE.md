# AdSkipper deploy bundle

The full plan and reasoning are in the doc "AdSkipper hosting: diagnosis, recommendation and migration plan".

| Path | Goes where | What it does |
| --- | --- | --- |
| `Dockerfile`, `.dockerignore` | root of your server repo | CPU-only PyTorch image, non-root, tini, healthcheck; amd64 + arm64 |
| `requirements-torch.txt` (you create) | root of your server repo | just `torch==<version you run today>` |
| `server_patches/health.py` | next to `server.py` | `/healthz`, `/readyz`, `/v2/state`, watchdog, Healthchecks heartbeat, feedback rate limiter |
| `docker-compose.yml`, `Caddyfile`, `.env.example`, `backup.env.example` | `/opt/adskipper` on the VM | detector + Caddy (auto TLS) |
| `deploy/bootstrap-server.sh` | run once as root on a new VM | firewall (OCI iptables aware), Docker, unattended upgrades, dirs |
| `deploy/deploy.sh` | `/opt/adskipper/deploy` | build `adskipper:<git sha>`, deploy, wait for `/readyz`, auto-rollback; `--rollback` |
| `deploy/backup.sh` + `adskipper-backup.{service,timer}` | `/opt/adskipper/deploy`, `/etc/systemd/system` | nightly restic backup of `/data` (SQLite-safe) to another provider |
| `deploy/ngrok-legacy.service` | `/etc/systemd/system` (transition only) | serve the old ngrok static domain from the VM |
| `tools/bench_cnn14.py` | laptop + VM | cores needed for 3 streams; ARM vs x86 embedding check |
| `tools/compare_state.py` | anywhere | shadow-mode agreement between laptop and VM |
| `app/ad_state_client.dart` | Flutter app | remote config, `/v2/state` client, fail-safe `pickTarget` |
| `dist/config.json` | public `adskipper-dist` repo with GitHub Pages | the app's remote config |

Quick start on the VM after bootstrap:

```bash
cd /opt/adskipper
cp .env.example .env && chmod 600 .env && nano .env     # DOMAIN, ACME_EMAIL, ping URLs
./deploy/deploy.sh
curl -s https://api.$DOMAIN/readyz | python3 -m json.tool
```

Secrets live only in `/opt/adskipper/.env` and `/opt/adskipper/backup.env` (chmod 600, never in git).
