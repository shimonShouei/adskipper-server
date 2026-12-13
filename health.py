"""Health, readiness, freshness-aware state and a self-exiting watchdog for the AdSkipper detector.

Framework-agnostic: no web-framework imports. Wire it into server.py like this:

    from health import HealthTracker
    health = HealthTracker(reconnect=lambda station: streams[station].reconnect())

    # stream reader, after each decoded audio chunk:     health.mark_audio(station)
    # after each smoothed + hysteresis decision:           health.mark_decision(station, is_ad, p)
    # once the checkpoint + classifier are loaded:         health.model_loaded(version_string)
    # anywhere in the main loop (at least every few s):    health.tick()
    health.start()   # watchdog + Healthchecks.io heartbeat threads

    # Endpoints (status code, JSON-serialisable dict):
    #   GET /healthz   -> health.liveness()
    #   GET /readyz    -> health.readiness()
    #   GET /v2/state  -> (200, health.state_v2())
    # Keep the existing /state handler exactly as it is for app v1.2.6.

Hard rule this file enforces: a station whose audio is stale, or whose detector is still warming up,
is reported as "unknown", never as "content" or "ad". The app must not act on "unknown".
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

log = logging.getLogger("adskipper.health")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


STATIONS = [s.strip() for s in os.environ.get("ADSKIPPER_STATIONS", "103fm,glz,kan_bet").split(",") if s.strip()]
STALE_AUDIO_S = _env_float("ADSKIPPER_STALE_AUDIO_S", 10)        # older audio => "unknown"
STALE_DECISION_S = _env_float("ADSKIPPER_STALE_DECISION_S", 15)  # no new decision (detector thread dead/slow) => "unknown"
RECONNECT_AFTER_S = _env_float("ADSKIPPER_RECONNECT_AFTER_S", 30)  # silent station => reconnect
EXIT_TICK_STALE_S = _env_float("ADSKIPPER_EXIT_TICK_STALE_S", 60)  # main loop frozen => exit
EXIT_ALL_SILENT_S = _env_float("ADSKIPPER_EXIT_ALL_SILENT_S", 300) # every station silent => exit
STARTUP_GRACE_S = _env_float("ADSKIPPER_STARTUP_GRACE_S", 180)     # model load + first connects
HC_DETECTOR_URL = os.environ.get("ADSKIPPER_HC_DETECTOR_URL", "").strip()
# Optional, lower priority: one Healthchecks check per station, e.g. ADSKIPPER_HC_STATION_GLZ_URL.
# Give these a long grace (~30 min) so a station's own short outage doesn't page you.
HC_STATION_URLS = {
    s: os.environ.get(f"ADSKIPPER_HC_STATION_{s.upper()}_URL", "").strip() for s in STATIONS
}


@dataclass
class _Station:
    last_audio: float = 0.0
    last_decision: float = 0.0
    is_ad: Optional[bool] = None
    p: Optional[float] = None
    since: float = 0.0          # wall-clock time the server heard the current status begin
    last_reconnect: float = 0.0


@dataclass
class HealthTracker:
    reconnect: Optional[Callable[[str], None]] = None
    stations: list[str] = field(default_factory=lambda: list(STATIONS))

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._st = {s: _Station() for s in self.stations}
        self._started = time.time()
        self._last_tick = time.time()
        self._model_version: Optional[str] = None

    # ---- called from the pipeline -------------------------------------------------------------
    def tick(self) -> None:
        self._last_tick = time.time()

    def model_loaded(self, version: str) -> None:
        self._model_version = version

    def mark_audio(self, station: str) -> None:
        st = self._st.get(station)  # called from the PCM reader thread: an unknown id must never raise there
        if st is not None:
            st.last_audio = time.time()

    def reset_station(self, station: str, since: Optional[float] = None) -> None:
        """Stream (re)connected: the old verdict is void until the first decision after the pre-roll."""
        with self._lock:
            st = self._st.get(station)
            if st is not None:
                st.is_ad, st.p, st.last_decision, st.since = None, None, 0.0, since or time.time()

    def mark_decision(self, station: str, is_ad: bool, p: Optional[float] = None,
                      heard_at: Optional[float] = None) -> None:
        """heard_at: wall-clock time of the newest audio this decision used (defaults to now)."""
        now = time.time()
        with self._lock:
            st = self._st.get(station)
            if st is None:
                return
            if st.is_ad is None or st.is_ad != is_ad:
                st.since = heard_at or now
            st.is_ad, st.p, st.last_decision = is_ad, p, now

    # ---- views --------------------------------------------------------------------------------
    def _station_view(self, name: str, now: float) -> dict:
        st = self._st[name]
        audio_age = (now - st.last_audio) if st.last_audio else None
        fresh = audio_age is not None and audio_age <= STALE_AUDIO_S
        decided = st.last_decision and (now - st.last_decision) <= STALE_DECISION_S
        if not fresh or not decided or st.is_ad is None or self._model_version is None:
            status = "unknown"
        else:
            status = "ad" if st.is_ad else "content"
        return {
            "status": status,
            "since": round(st.since, 2) if st.since else None,
            "p": None if st.p is None else round(float(st.p), 4),
            "audio_age_s": None if audio_age is None else round(audio_age, 1),
        }

    def state_v2(self) -> dict:
        now = time.time()
        with self._lock:
            stations = {s: self._station_view(s, now) for s in self.stations}
        return {"schema": 2, "server_time": round(now, 2), "model_version": self._model_version,
                "stations": stations}

    def liveness(self) -> tuple[int, dict]:
        age = time.time() - self._last_tick
        ok = age <= EXIT_TICK_STALE_S
        return (200 if ok else 503), {"ok": ok, "main_loop_age_s": round(age, 1)}

    def readiness(self) -> tuple[int, dict]:
        """Ready = model loaded AND main loop ticking AND at least one station fresh.

        A single station whose own stream is down is the station's problem, not ours: it shows as
        "unknown" in /v2/state and in `degraded`, and alerts via its own per-station check, but it
        must not fail deploys, the detector heartbeat or the uptime probe.
        """
        state = self.state_v2()
        live_code, _ = self.liveness()
        unknown = sorted(k for k, v in state["stations"].items() if v["status"] == "unknown")
        any_fresh = len(unknown) < len(state["stations"])
        ok = self._model_version is not None and live_code == 200 and any_fresh
        return (200 if ok else 503), {"ready": ok, "degraded": unknown, **state}

    # ---- background threads -------------------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._watchdog, name="watchdog", daemon=True).start()
        if HC_DETECTOR_URL or any(HC_STATION_URLS.values()):
            threading.Thread(target=self._heartbeat, name="hc-heartbeat", daemon=True).start()

    def _watchdog(self) -> None:
        while True:
            time.sleep(5)
            now = time.time()
            if now - self._started < STARTUP_GRACE_S:
                continue
            # 1) a single silent station: ask the pipeline to reconnect it (at most every 30 s)
            for name, st in self._st.items():
                silent = now - (st.last_audio or self._started)
                if silent > RECONNECT_AFTER_S and now - st.last_reconnect > RECONNECT_AFTER_S:
                    st.last_reconnect = now
                    log.warning("station %s silent for %.0fs -> reconnect", name, silent)
                    if self.reconnect:
                        try:
                            self.reconnect(name)
                        except Exception:  # never let the watchdog die
                            log.exception("reconnect(%s) failed", name)
            # 2) wedged process: exit so Docker's restart policy brings up a clean one
            tick_age = now - self._last_tick
            all_silent = all(now - (st.last_audio or self._started) > EXIT_ALL_SILENT_S
                             for st in self._st.values())
            if tick_age > EXIT_TICK_STALE_S or all_silent:
                log.critical("watchdog: exiting (main_loop_age=%.0fs, all_silent=%s)", tick_age, all_silent)
                logging.shutdown()
                os._exit(1)

    def _heartbeat(self) -> None:
        """Ping Healthchecks.io only while ready, so 'up but deaf' raises an alert too."""
        # Not ready => no ping. Healthchecks alerts after the check's grace period (set it to ~3 min),
        # which also covers restarts without paging you for every short warm-up.
        # Per-station checks (optional) ping only while that station is fresh.
        while True:
            code, body = self.readiness()
            if code == 200:
                self._ping(HC_DETECTOR_URL, json.dumps(body["stations"]).encode()[:10000])
            for name, view in body["stations"].items():
                url = HC_STATION_URLS.get(name)
                if url and view["status"] != "unknown":
                    self._ping(url)
            time.sleep(60)

    @staticmethod
    def _ping(url: str, data: Optional[bytes] = None) -> None:
        if not url:
            return
        try:
            urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
        except Exception as e:  # network blips must not kill the heartbeat thread
            log.warning("healthchecks ping failed (%s): %s", url[:40], e)


def hc_ping(base_url: str, suffix: str = "") -> None:
    """Healthchecks.io ping (suffix '' = success, '/start', '/fail'). Never raises."""
    HealthTracker._ping(base_url.rstrip("/") + suffix if base_url else "")


class FeedbackRateLimiter:
    """Per-install sliding-window limit for 'ad / not ad' taps, to stop one client from poisoning retrain."""

    def __init__(self, max_per_hour: Optional[int] = None) -> None:
        self.max = max_per_hour or int(os.environ.get("ADSKIPPER_FEEDBACK_MAX_PER_HOUR", "60"))
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, install_id: str) -> bool:
        now = time.time()
        with self._lock:
            hits = [t for t in self._hits.get(install_id, []) if now - t < 3600]
            if len(hits) >= self.max:
                self._hits[install_id] = hits
                return False
            hits.append(now)
            self._hits[install_id] = hits
            return True
