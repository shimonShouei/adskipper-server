"""Extra benchmark: the REAL per-tick work of server.py's Detector.tick() (embed incl. 16k->32k resample, scaler+LR,
and the fingerprint matcher on 6 s per frame), not just the CNN14 forward. Read-only use of the server modules.
  python bench_real_pipeline.py --server-dir /path/to/server --clip some_30s_16k_mono.wav --frames 3 --iters 40
"""
import argparse, os, sys, time, wave, statistics
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--server-dir", required=True); ap.add_argument("--clip", required=True)
ap.add_argument("--frames", type=int, default=3, help="frames per tick (3 = steady state; 8 = 103FM burst; 45 = resume after a stall)")
ap.add_argument("--iters", type=int, default=40); ap.add_argument("--no-fp", action="store_true")
ap.add_argument("--digest", action="store_true", help="print fingerprint peak/hash digests of the first 6 s (run on x86 and ARM: they should match)")
a = ap.parse_args()
sys.path.insert(0, a.server_dir); os.chdir(a.server_dir)
from detector import Model
from fingerprint import Library
SR, W = 16000, 32000
with wave.open(a.clip, "rb") as w:
    assert w.getframerate() == SR and w.getnchannels() == 1
    y = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
y = np.tile(y, int(np.ceil((a.frames + 12) * SR / len(y))) + 1)  # enough audio for N consecutive 1 s hops
if a.digest:
    import hashlib
    from fingerprint import peaks, hashes
    pk = peaks(y[:6 * SR]); h, t = hashes(pk)
    print("fp digest: peaks=%d sha1=%s | hashes=%d sha1=%s" % (len(pk), hashlib.sha1(pk.tobytes()).hexdigest()[:12], len(h), hashlib.sha1(h.tobytes() + t.tobytes()).hexdigest()[:12]))
m = Model()
lib = None if a.no_fp else Library.load(os.path.join(a.server_dir, "models/fp_library.pkl"))
import torch; print("torch threads:", torch.get_num_threads(), "clip s:", len(y) / SR, "frames/tick:", a.frames, "fp:", lib is not None)
def tick(k):
    off = (k * 7919) % (len(y) - 8 * SR)
    frames = np.stack([y[off + i * SR: off + i * SR + W] for i in range(a.frames)])
    t0, c0 = time.perf_counter(), time.process_time()
    m.predict_frames(frames); t1 = time.perf_counter()
    if lib:
        for i in range(a.frames):
            lib.active(y[off + i * SR + W - 6 * SR if off + i * SR + W - 6 * SR >= 0 else 0: off + i * SR + W], min_votes=15)
    t2, c2 = time.perf_counter(), time.process_time()
    return t1 - t0, t2 - t1, c2 - c0
for k in range(3): tick(k)
R = [tick(k) for k in range(a.iters)]
emb = [r[0] for r in R]; fp = [r[1] for r in R]; tot = [r[0] + r[1] for r in R]; cpu = [r[2] for r in R]
p95 = lambda v: sorted(v)[max(0, int(0.95 * len(v)) - 1)]
print(f"embed+clf: p50={statistics.median(emb)*1000:.0f} ms p95={p95(emb)*1000:.0f} ms | fingerprint: p50={statistics.median(fp)*1000:.0f} ms p95={p95(fp)*1000:.0f} ms")
print(f"tick total: p50={statistics.median(tot)*1000:.0f} ms p95={p95(tot)*1000:.0f} ms  cpu/tick mean={statistics.mean(cpu)*1000:.0f} ms")
print(f"steady-state (1 tick/s): cores_used={statistics.mean(cpu):.2f}  headroom(p95)={1.0/p95(tot):.1f}x")
