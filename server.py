"""AdSkipper live service: one upstream relay + ffmpeg decoder per station, a shared detector loop
(PANNs classifier + known-ad fingerprints + hysteresis) and a small HTTP server for /state, /stream/<id> and the web app."""
import threading, subprocess, time, json, os, sys, collections, urllib.request, wave, argparse, traceback
import numpy as np
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from detector import Model, Hysteresis
from fingerprint import Library
from common import DATA_DIR, data_path
from health import HealthTracker, FeedbackRateLimiter, hc_ping
STATIONS = {
    "103fm": dict(name="103FM", url="https://cdn.cybercdn.live/103FM/Live/icecast.audio", referer="https://103fm.maariv.co.il/", preroll_s=16),
    "glz": dict(name="GLZ (Galei Tzahal)", url="https://glzwizzlv.bynetcdn.com/glz_mp3", referer="https://glfrp.glz.co.il/", preroll_s=3),
    "kan_bet": dict(name="Kan Bet", url="https://playerservices.streamtheworld.com/api/livestream-redirect/KAN_BET.mp3?dist=coolsite", referer="https://www.kan.org.il/", preroll_s=3),
}
APP_DIR = os.environ.get("ADSKIPPER_APP_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_web"))  # Flutter web build, served at /app/
MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".mjs": "application/javascript", ".json": "application/json",
        ".wasm": "application/wasm", ".png": "image/png", ".ico": "image/x-icon", ".ttf": "font/ttf", ".otf": "font/otf", ".css": "text/css",
        ".svg": "image/svg+xml", ".bin": "application/octet-stream", ".frag": "application/octet-stream", ".symbols": "text/plain"}
AD_BACKDATE_S = 3.0       # an "ad" decision is stamped this much before the frame that triggered it (min. measured detection lag)
CONTENT_BACKDATE_S = 4.0  # a "content" decision is stamped this much earlier (exit hysteresis); errs toward not cutting content
CHUNK_RING = 240          # ~60 s of 4 KB MP3 chunks kept per station for /join
SUSPEND_GAP_S = 30        # detector loop gap that means the box was frozen/suspended
MP3_KBPS = {1: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320], 2: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]}
def mp3_byterate(b):
    """bytes/s of a CBR MP3 stream from its first frame header (falls back to 128 kbps)."""
    for i in range(len(b) - 4):
        if b[i] == 0xFF and (b[i + 1] & 0xE6) == 0xE2:  # sync + layer III
            ver = 1 if (b[i + 1] >> 3) & 3 == 3 else 2; br = MP3_KBPS[ver][(b[i + 2] >> 4) & 15]
            if br: return br * 1000 / 8
    return 16000.0
SR = 16000; RING_S = 200; LOG = os.path.join(DATA_DIR, "logs"); os.makedirs(os.path.join(LOG, "clips"), exist_ok=True)
def now(): return time.time()
# Freshness/health layer (health.py). Station ids come from STATIONS so they can never drift from the real ones.
HEALTH = HealthTracker(stations=list(STATIONS), reconnect=lambda sid: STATE["st"][sid].force_reconnect("watchdog: silent"))
FB_LIMIT = FeedbackRateLimiter()
def fpname(m): return m["brand"] if m["brand"] not in ("nan", "", "None") else m["note"][:30]
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

class Station:
    def __init__(self, sid, cfg):
        self.sid, self.cfg = sid, cfg; self.lock = threading.Lock()
        self.ring = np.zeros(RING_S * SR, np.float32); self.wpos = 0  # total samples written
        self.listeners = {}; self.burst = collections.deque(maxlen=48)  # recent mp3 chunks for fast start
        self.connected_at = None; self.online = False; self.reconnects = 0; self.conn_sample = 0; self.reset = False; self.proc = 0; self.burst_s = None
        self.state = "content"; self.since = now(); self.p = 0.0; self.p_smooth = 0.0; self.fp = None
        self.hyst = None; self.cur_break = None; self.breaks = collections.deque(maxlen=200)
        # MP3 relay ring on the shared stream timeline: byte offset (since this connection) -> stream time
        self.rlock = threading.Lock(); self.epoch = 0; self.bytes_total = 0; self.chunks = collections.deque(maxlen=CHUNK_RING)
        self.byterate = 16000.0; self.up = None; self.last_tf = None
        self.timeline = collections.deque(maxlen=60)  # (stream_ts, "ad"|"content"), stamps already back-dated
        threading.Thread(target=self.relay, daemon=True).start()
    # --- upstream relay: one HTTP connection, bytes -> ffmpeg decoder + browser listeners
    def relay(self):
        while True:
            dec = None
            try:
                req = urllib.request.Request(self.cfg["url"], headers={"Referer": self.cfg["referer"], "User-Agent": "Mozilla/5.0"})
                up = urllib.request.urlopen(req, timeout=20)
                dec = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-f", "mp3", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                threading.Thread(target=self.pcm_reader, args=(dec,), daemon=True).start()
                with self.rlock:  # new connection = new epoch; listeners of the old one are closed (the app re-joins)
                    self.epoch += 1; self.bytes_total = 0; self.chunks.clear()
                    for L in self.listeners.values(): L.alive = False
                self.up = up
                self.connected_at = now(); self.conn_sample = self.wpos; self.burst_s = None; self.reset = True; self.online = True; log(self.sid, "connected")
                first = True
                while True:
                    b = up.read(4096)
                    if not b: raise IOError("upstream EOF")
                    if first: self.byterate = mp3_byterate(b); first = False
                    dec.stdin.write(b); dec.stdin.flush()
                    self.burst.append(b)
                    with self.rlock:
                        self.chunks.append((self.bytes_total, b)); self.bytes_total += len(b)
                        for L in list(self.listeners.values()):
                            if L.alive: L.q.append(b); L.qbytes += len(b)
            except Exception as e:
                log(self.sid, "stream error:", repr(e)[:120])
            self.online = False; self.reconnects += 1
            if dec:
                try: dec.stdin.close(); dec.kill()
                except Exception: pass
            time.sleep(2)
    def pcm_reader(self, dec):
        while True:
            b = dec.stdout.read(3200)  # 0.1 s
            if not b: return
            x = np.frombuffer(b[:len(b) // 2 * 2], np.int16).astype(np.float32) / 32768
            with self.lock:
                i = self.wpos % len(self.ring); n = len(x); k = min(n, len(self.ring) - i)
                self.ring[i:i + k] = x[:k]; self.ring[:n - k] = x[k:]; self.wpos += n
            HEALTH.mark_audio(self.sid)
    def last(self, sec):
        with self.lock: e = self.wpos
        return self.get(e - int(sec * SR), e)
    def get(self, a, b):
        """samples [a, b) by absolute index (must still be in the ring)."""
        with self.lock:
            a = max(a, self.wpos - len(self.ring), 0); idx = np.arange(a, b) % len(self.ring); return self.ring[idx].copy()

    def byte_ts(self, off):
        """stream time of byte `off` of the current connection (same clock as wall(): connect time + audio seconds - backlog)."""
        return (self.connected_at or now()) + off / self.byterate - (self.burst_s or 0.0)
    def edge_ts(self):
        return self.byte_ts(self.bytes_total) if self.online else None
    def sample_at(self, ts):
        """Absolute PCM index whose wall() is `ts` (clamped to what the ring still holds)."""
        return int(self.conn_sample + (ts - (self.connected_at or now()) + (self.burst_s or 0.0)) * SR)
    def force_reconnect(self, why):
        log(self.sid, "forcing reconnect:", why)
        try:
            if self.up: self.up.close()
        except Exception: pass
    def ready(self):
        return bool(self.online and self.wpos - self.conn_sample >= (self.cfg["preroll_s"] + 2) * SR)
    def wall(self, sample):
        """stream-time clock: connect time + audio seconds since connect (stable even though data arrives in bursts)."""
        # the CDN sends a backlog burst on connect, so audio time runs ahead of the real clock by that backlog
        if self.burst_s is None and self.connected_at and now() - self.connected_at >= 3:
            self.burst_s = max(0.0, (self.wpos - self.conn_sample) / SR - (now() - self.connected_at))
        return (self.connected_at or now()) + (sample - self.conn_sample) / SR - (self.burst_s or 0.0)

class Detector(threading.Thread):
    def __init__(self, stations, model, lib, fp_votes):
        super().__init__(daemon=True); self.st, self.m, self.lib, self.fp_votes = stations, model, lib, fp_votes
        c = model.cfg; self.plog = {s: open(os.path.join(LOG, f"p_{s}.csv"), "a") for s in stations}
        self.hcfg = dict(thr_on=c["thr_on"], thr_off=c["thr_off"], smooth=c["smooth"], enter_s=c["enter_s"], exit_s=c["exit_s"])
        for s in stations.values(): s.hyst = Hysteresis(**self.hcfg)
        self.blog = open(os.path.join(LOG, "breaks.jsonl"), "a"); self.tick_ms = 0; self.last_tick = now()
    def run(self):
        nxt = now()
        while True:
            nxt += 1.0; time.sleep(max(0, nxt - now()))
            try: self.tick()
            except Exception: traceback.print_exc()
            HEALTH.tick()  # the loop itself is alive (a hung tick() stops this and trips the watchdog)
    def tick(self):
        """Process every new 2 s frame (1 s hop) since the last tick. Streams arrive in bursts
        (103FM's CDN sends ~6 s of audio every ~6 s), so several frames may be pending."""
        t0 = now(); jobs = []; W, Hp = int(2 * SR), SR
        gap = t0 - self.last_tick; self.last_tick = t0
        if gap > SUSPEND_GAP_S:  # box was frozen/suspended: the audio we hold is stale, start over
            log(f"detector gap {gap:.0f}s (box suspended?): closing open breaks, reconnecting all stations")
            for s in self.st.values():
                if s.cur_break: self.close_break(s, s.last_tf, interrupted=True)
                s.force_reconnect("suspend gap")
        for s in self.st.values():
            e = s.edge_ts()
            if e is not None and s.burst_s is not None and t0 - e > 45: s.force_reconnect(f"stream {t0 - e:.0f}s behind real time")
            if s.reset:  # (re)connected: skip the connect pre-roll in *audio* time, restart hysteresis
                s.reset = False; s.proc = s.conn_sample + int(s.cfg["preroll_s"] * SR); s.hyst = Hysteresis(**self.hcfg)
                if s.cur_break: self.close_break(s, s.last_tf, interrupted=True)
                s.state = "content"; s.since = s.connected_at or t0
                HEALTH.reset_station(s.sid, s.since)  # /v2/state says "unknown" again until the first post-pre-roll decision
                s.timeline.clear(); s.timeline.append((s.since, "content"))
            with s.lock: w = s.wpos
            if w - s.proc > (RING_S - 20) * SR: s.proc = w - 10 * SR  # fell too far behind
            k = 0
            while s.proc + W <= w and k < 15:
                jobs.append((s, s.proc, w)); s.proc += Hp; k += 1
        if not jobs:
            if int(t0) % 30 == 0:
                maybe_reload_model(self)
            return
        if int(t0) % 30 == 0:
            maybe_reload_model(self)
        P = self.m.predict_frames(np.stack([s.get(a, a + W) for s, a, w in jobs]))
        for (s, a, w), p in zip(jobs, P):
            ok, v, meta = self.lib.active(s.get(a + W - 6 * SR, a + W), min_votes=self.fp_votes) if self.lib else (False, 0, None)
            tf = s.wall(a + W)  # stream-time of the frame end
            s.last_tf = tf
            prev = s.state; st, ps = s.hyst.step(float(p), ok)
            s.p, s.p_smooth, s.fp = float(p), ps, (fpname(meta) if ok else None)
            self.plog[s.sid].write(f"{tf:.1f},{p:.4f},{ps:.4f},{v},{int(ok)},{st}\n")
            if st != prev:
                # back-date the decision to when the listener actually hears the change (shared stream timeline)
                stamp = tf - (AD_BACKDATE_S if st == "ad" else CONTENT_BACKDATE_S)
                if s.timeline: stamp = max(stamp, s.timeline[-1][0] + 0.5)
                s.timeline.append((stamp, st))
                s.since = stamp
                if st == "ad": s.cur_break = dict(station=s.sid, start=stamp, start_hms=time.strftime("%H:%M:%S", time.localtime(stamp)), max_p=ps, fp_hits=[], end_sample=None)
                elif s.cur_break: self.close_break(s, stamp, a + W)
            s.state = st
            HEALTH.mark_decision(s.sid, st == "ad", float(p), heard_at=s.since)  # since = the v1 back-dated stamp, see health.py
            if st == "ad" and s.cur_break:
                s.cur_break["max_p"] = max(s.cur_break["max_p"], ps)
                if ok and fpname(meta) not in s.cur_break["fp_hits"]: s.cur_break["fp_hits"].append(fpname(meta))
        for f in self.plog.values(): f.flush()
        self.tick_ms = int((now() - t0) * 1000)
    def close_break(self, s, t1, end_sample=None, interrupted=False):
        b = s.cur_break; s.cur_break = None; b.pop("end_sample", None)
        if t1 is None: t1 = b["start"]
        b["end"] = t1; b["end_hms"] = time.strftime("%H:%M:%S", time.localtime(t1)); b["dur_s"] = round(t1 - b["start"], 1)
        if interrupted: b["interrupted"] = True
        if b["dur_s"] < 0 or b["dur_s"] > 1800:  # impossible (clock jump / suspension): never log it
            log("dropping implausible break", s.sid, b["start_hms"], b["dur_s"]); return
        if interrupted:  # cut short by a reconnect: keep it in the log, flagged, without a clip
            s.breaks.append(b); self.blog.write(json.dumps(b, ensure_ascii=False) + "\n"); self.blog.flush(); return
        # save the break's audio (+12 s before its detected start) for spot checks
        with s.lock: w = s.wpos
        e = end_sample or w; sec = min(b["dur_s"] + 12, RING_S - 10); y = s.get(e - int(sec * SR), e)
        fn = os.path.join(LOG, "clips", f"{s.sid}_{b['start_hms'].replace(':', '')}.wav")
        with wave.open(fn, "wb") as wv:
            wv.setnchannels(1); wv.setsampwidth(2); wv.setframerate(SR); wv.writeframes((y * 32767).astype(np.int16).tobytes())
        b["clip"] = fn; b["clip_offset_of_start_s"] = round(len(y) / SR - b["dur_s"], 1); s.breaks.append(b)
        self.blog.write(json.dumps(b, ensure_ascii=False) + "\n"); self.blog.flush(); log("BREAK", json.dumps(b, ensure_ascii=False))

def maybe_reload_model(det):
    """Pick up a model that a successful nightly retrain just wrote, without dropping the streams."""
    path = data_path("models", "ad_clf.pkl")
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return
    if getattr(det, "_model_mtime", 0) == 0:
        det._model_mtime = mt
        return
    if mt <= det._model_mtime:
        return
    try:
        new = Model(path)
        det.m = new
        c = new.cfg
        det.hcfg = dict(thr_on=c["thr_on"], thr_off=c["thr_off"], smooth=c.get("smooth", 7),
                        enter_s=c.get("enter_s", 2), exit_s=c.get("exit_s", 4))
        det.fp_votes = c.get("fp_votes", det.fp_votes)
        for st in det.st.values():
            if st.hyst:
                st.hyst.thr_on, st.hyst.thr_off = det.hcfg["thr_on"], det.hcfg["thr_off"]
                st.hyst.enter_s, st.hyst.exit_s = det.hcfg["enter_s"], det.hcfg["exit_s"]
        det._model_mtime = mt
        HEALTH.model_loaded(model_version(path)); log("reloaded model", new.m["kind"], new.cfg)
    except Exception:
        traceback.print_exc()

class NightlyRetrain(threading.Thread):
    """Run retrain.py around 03:15 local time (Asia/Hebron on this box) if there is new feedback."""
    def __init__(self):
        super().__init__(daemon=True)
    def run(self):
        import datetime
        while True:
            now_l = datetime.datetime.now()
            target = now_l.replace(hour=3, minute=15, second=0, microsecond=0)
            if now_l >= target:
                target += datetime.timedelta(days=1)
            # poll the wall clock: a long sleep can overshoot or miss if the box is paused
            while datetime.datetime.now() < target:
                time.sleep(60)
            if (datetime.datetime.now() - target).total_seconds() > 6 * 3600:
                continue
            hc = os.environ.get("ADSKIPPER_HC_RETRAIN_URL", "").strip()
            try:
                log("nightly retrain starting"); hc_ping(hc, "/start")
                env = {**os.environ, "TORCH_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}  # leave the cores to the detector
                r = subprocess.run([sys.executable, os.path.join(HERE, "retrain.py")], env=env, preexec_fn=lambda: os.nice(10),
                                   cwd=HERE, capture_output=True, text=True, timeout=1800)
                (log("nightly retrain:\n" + (r.stdout or r.stderr or "")[-2000:]) if (r.stdout or r.stderr) else None)
                if r.returncode:
                    log("nightly retrain exited", r.returncode)
                hc_ping(hc, "" if r.returncode == 0 else "/fail")
            except Exception:
                traceback.print_exc(); hc_ping(hc, "/fail")

def model_version(path):
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(path)))

FB_DIR = os.path.join(LOG, "feedback")
FB_LOCK = threading.Lock()
os.makedirs(os.path.join(FB_DIR, "clips"), exist_ok=True)

def save_feedback(station_id, label, heard_ts=None, extra=None):
    """Cut ~30 s of what the listener heard from the PCM ring and label it ad/content."""
    if label not in ("ad", "content"):
        return 400, {"error": "label must be 'ad' or 'content'"}
    s = STATE["st"].get(station_id)
    if not s:
        return 404, {"error": "no such station"}
    if not s.online and s.wpos == 0:
        return 503, {"error": "station offline, no audio to save"}
    # default to the newest audio still in the ring
    ts = float(heard_ts) if heard_ts is not None else (s.edge_ts() or now())
    end_samp = s.sample_at(ts + 2.0)          # a couple of seconds after the tap (they are usually late)
    start_samp = s.sample_at(ts - 28.0)
    with s.lock:
        ring_start = max(0, s.wpos - len(s.ring))
        w = s.wpos
    start_samp = int(max(start_samp, ring_start, s.conn_sample))
    end_samp = int(min(max(end_samp, start_samp + int(2 * SR)), w))
    if end_samp - start_samp < 2 * SR:
        return 409, {"error": "not enough audio in the buffer for that moment (the station may have just reconnected)"}
    y = s.get(start_samp, end_samp)
    with FB_LOCK:
        lp = os.path.join(FB_DIR, "labels.jsonl")
        n = 1
        if os.path.isfile(lp):
            with open(lp) as f: n = 1 + sum(1 for line in f if line.strip())
        fid = f"{station_id}_{time.strftime('%Y%m%d_%H%M%S')}_{label}_{n}"
        fn = os.path.join(FB_DIR, "clips", fid + ".wav")
        with wave.open(fn, "wb") as wv:
            wv.setnchannels(1); wv.setsampwidth(2); wv.setframerate(SR)
            wv.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
        rec = dict(id=fid, station=station_id, label=label, heard_ts=round(ts, 3),
                   start_ts=round(s.wall(start_samp), 3), end_ts=round(s.wall(end_samp), 3),
                   dur_s=round(len(y) / SR, 2), clip=fn, saved_at=now(),
                   detector_state=s.state, p_ad=round(s.p, 3))
        if extra:
            rec["client"] = extra
        with open(os.path.join(FB_DIR, "labels.jsonl"), "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log("feedback", fid, label, f"{rec['dur_s']}s")
    return 200, rec

def feedback_status():
    rows = []
    path = os.path.join(FB_DIR, "labels.jsonl")
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    last = None
    rp = data_path("reports", "retrain.json")
    if os.path.isfile(rp):
        try:
            last = json.load(open(rp))
        except Exception:
            last = None
    return dict(n=len(rows), n_ad=sum(1 for r in rows if r.get("label") == "ad"),
                n_content=sum(1 for r in rows if r.get("label") == "content"),
                recent=[{k: r.get(k) for k in ("id", "station", "label", "dur_s", "saved_at")} for r in rows[-10:]],
                last_retrain=None if not last else {k: last[k] for k in
                    ("time", "decision", "replaced", "n_feedback_frames", "reason") if k in last})

STATE = {}
class Listener:
    def __init__(self): self.q = collections.deque(); self.qbytes = 0; self.alive = True

def snapshot(full=True):
    t = now(); out = {"time": t, "detector_tick_ms": STATE["det"].tick_ms, "stations": {}}
    for sid, s in STATE["st"].items():
        e = s.edge_ts()
        d = dict(name=s.cfg["name"], state=s.state if s.online else "offline", p_ad=round(s.p, 3), p_smooth=round(s.p_smooth, 3),
                 since=s.since, in_state_s=round(t - s.since, 1), fp_match=s.fp, online=s.online, reconnects=s.reconnects,
                 warming_up=bool(s.online and not s.ready()), edge_ts=round(e, 2) if e else None,
                 timeline=[[round(a, 2), b] for a, b in list(s.timeline)[-8:]],
                 recent_breaks=[{k: b[k] for k in ("start_hms", "end_hms", "dur_s", "max_p", "fp_hits")} for b in list(s.breaks)[-(10 if full else 5):]])
        out["stations"][sid] = d
    return out

def qarg(path, k, default=None, typ=str):
    from urllib.parse import urlparse, parse_qs
    v = parse_qs(urlparse(path).query).get(k)
    try: return typ(v[0]) if v else default
    except Exception: return default

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, ngrok-skip-browser-warning")
    def send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self._cors(); self.end_headers(); self.wfile.write(body)
    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.end_headers()
    def do_POST(self):
        p = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        if n > 64_000:
            return self.send(413, b"too large", "text/plain")
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode() or "{}")
        except Exception:
            return self.send(400, b"invalid json", "text/plain")
        if p == "/feedback":
            who = str(body.get("install_id") or (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip())[:64]
            if not FB_LIMIT.allow(who):
                return self.send(429, json.dumps({"error": "too many feedback taps, try later"}).encode(), "application/json")
            sid = (body.get("station") or body.get("station_id") or "").strip()
            label = (body.get("label") or "").strip()
            heard = body.get("heard_ts")
            extra = {k: body[k] for k in ("behind_live_s", "delay_s", "app", "install_id") if k in body}
            code, rec = save_feedback(sid, label, heard, extra or None)
            return self.send(code, json.dumps(rec, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        return self.send(404, b"not found", "text/plain")
    def serve_app(self, p):
        if p == "/app": self.send_response(301); self.send_header("Location", "/app/"); self.end_headers(); return
        rel = os.path.normpath(p[len("/app/"):] or "index.html").lstrip("/")
        fn = os.path.join(APP_DIR, rel)
        if rel.startswith("..") or not os.path.isfile(fn): fn = os.path.join(APP_DIR, "index.html")  # SPA routes
        if not os.path.isfile(fn): return self.send(404, b"app not built", "text/plain")
        return self.send(200, open(fn, "rb").read(), MIME.get(os.path.splitext(fn)[1], "application/octet-stream"))
    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self.send(200, open(os.path.join(HERE, "web/index.html"), "rb").read(), "text/html; charset=utf-8")
        if p == "/app" or p.startswith("/app/"): return self.serve_app(p)
        if p == "/healthz":
            code, body = HEALTH.liveness(); return self.send(code, json.dumps(body).encode(), "application/json")
        if p == "/readyz":
            code, body = HEALTH.readiness(); return self.send(code, json.dumps(body).encode(), "application/json")
        if p == "/v2/state":
            return self.send(200, json.dumps(HEALTH.state_v2()).encode(), "application/json; charset=utf-8")
        if p == "/state":
            return self.send(200, json.dumps(snapshot(), ensure_ascii=False).encode(), "application/json; charset=utf-8")
        if p == "/feedback":
            return self.send(200, json.dumps(feedback_status(), ensure_ascii=False).encode(), "application/json; charset=utf-8")
        if p.startswith("/join/"):
            # Pick where a new listener starts on the stream timeline: `delay` seconds behind the live edge.
            s = STATE["st"].get(p.split("/")[2])
            if not s: return self.send(404, b"no such station", "text/plain")
            delay = max(0.0, min(30.0, qarg(self.path, "delay", 6.0, float)))
            with s.rlock:
                if not s.online or not s.chunks: return self.send(503, b"station offline", "text/plain")
                target = s.bytes_total - delay * s.byterate
                off = next((o for o, _ in s.chunks if o >= target), s.chunks[-1][0])
                epoch, total = s.epoch, s.bytes_total
            out = dict(station=s.sid, epoch=epoch, offset=off, start_ts=round(s.byte_ts(off), 3), edge_ts=round(s.byte_ts(total), 3),
                       server_time=round(now(), 3), byterate=s.byterate, url=f"/stream/{s.sid}?epoch={epoch}&offset={off}")
            return self.send(200, json.dumps(out).encode(), "application/json")
        if p.startswith("/stream/"):
            s = STATE["st"].get(p.split("/")[2])
            if not s: return self.send(404, b"no such station", "text/plain")
            epoch, off = qarg(self.path, "epoch", None, int), qarg(self.path, "offset", None, int)
            max_lag = qarg(self.path, "max_lag", 20.0, float)  # seconds queued for a slow client before we drop it
            L = Listener()
            with s.rlock:
                if epoch is not None:
                    if epoch != s.epoch or not s.chunks or off < s.chunks[0][0]:
                        return self.send(410, b"join expired, call /join again", "text/plain")
                    for o, b in s.chunks:
                        if o >= off: L.q.append(b); L.qbytes += len(b)
                else:  # legacy client (old APK / POC page): a few seconds behind the edge
                    for _, b in list(s.chunks)[-16:]: L.q.append(b); L.qbytes += len(b)
                s.listeners[id(L)] = L
            try:
                self.send_response(200); self.send_header("Content-Type", "audio/mpeg"); self.send_header("Cache-Control", "no-store"); self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close"); self.end_headers()
                initial = L.qbytes
                while L.alive:
                    if L.q:
                        b = L.q.popleft(); L.qbytes -= len(b); self.wfile.write(b)
                        if L.qbytes > initial + max_lag * s.byterate:  # client fell too far behind: close, the app re-joins at the edge
                            log(s.sid, f"dropping slow listener ({L.qbytes / s.byterate:.0f}s queued)"); break
                    else: time.sleep(0.05)
            except Exception: pass
            finally: s.listeners.pop(id(L), None)
            return
        if p == "/events":
            # Server-sent events: a snapshot when any station changes state, otherwise a heartbeat every `hb` seconds.
            hb = max(1.0, min(120.0, qarg(self.path, "hb", 5.0, float)))
            try:
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("X-Accel-Buffering", "no"); self.end_headers()
                last_sig, last_t = None, 0
                while True:
                    sig = tuple((sid, s.state, s.online, bool(s.online and not s.ready()), s.fp, s.timeline[-1][0] if s.timeline else 0) for sid, s in STATE["st"].items())
                    if sig != last_sig or now() - last_t >= hb:
                        body = json.dumps(snapshot(full=False), ensure_ascii=False, separators=(",", ":"))
                        self.wfile.write(f"data: {body}\n\n".encode()); self.wfile.flush(); last_sig, last_t = sig, now()
                    time.sleep(0.5)
            except Exception: pass
            return
        self.send(404, b"not found", "text/plain")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=int(os.environ.get("ADSKIPPER_PORT", "8765"))); ap.add_argument("--no-fp", action="store_true")
    a = ap.parse_args()
    m = Model(); lib = None if a.no_fp else Library.load(data_path("models", "fp_library.pkl", seed="models/fp_library.pkl"))
    HEALTH.model_loaded(model_version(data_path("models", "ad_clf.pkl")))
    st = {k: Station(k, v) for k, v in STATIONS.items()}
    det = Detector(st, m, lib, m.cfg.get("fp_votes", 15)); det.start(); STATE.update(st=st, det=det)
    NightlyRetrain().start(); HEALTH.start()
    log("model", m.m["kind"], m.cfg, "| listening on", a.port)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), H); srv.daemon_threads = True; srv.serve_forever()
