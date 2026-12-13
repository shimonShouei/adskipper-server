"""Landmark (Shazam-style) fingerprint library of known ad spots + rolling-buffer matcher.
Peak/hash parameters copied from talk_show_analyzer's find_repeats.py (8 kHz, 512/256 STFT)."""
import numpy as np, pickle
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly
SR8, NFFT, HOP = 8000, 512, 256; FPS = SR8 / HOP
FMIN, FMAX = 8, 200; FANOUT, DTMAX, DFMAX = 5, 40, 40; NBR = 13

def peaks(y16):
    y = resample_poly(y16, 1, 2).astype(np.float32) * 32768
    n = (len(y) - NFFT) // HOP + 1
    if n <= NBR: return np.zeros((0, 2), np.int64)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    S = np.log1p(np.abs(np.fft.rfft(y[idx] * np.hanning(NFFT), axis=1))[:, FMIN:FMAX])
    mx = maximum_filter(S, size=(NBR, NBR), mode="constant")
    thr = np.median(S, axis=1, keepdims=True) + 1.0
    t, f = np.nonzero((S == mx) & (S > thr) & (S > 0.5))
    o = np.lexsort((f, t)); return np.stack([t[o], f[o]], 1).astype(np.int64)

def hashes(pk):
    t, f = pk[:, 0], pk[:, 1]; H, T = [], []
    for k in range(1, 4 * FANOUT):
        if k >= len(t): break
        dtt = t[k:] - t[:-k]; dff = f[k:] - f[:-k]
        ok = (dtt > 0) & (dtt <= DTMAX) & (np.abs(dff) <= DFMAX)
        H.append((f[:-k][ok] << 14) | ((dff[ok] + DFMAX) << 6) | dtt[ok]); T.append(t[:-k][ok])
    if not H: return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(H), np.concatenate(T)

class Library:
    def __init__(self): self.H = np.zeros(0, np.int64); self.C = self.T = self.H; self.meta = []
    def add(self, y16, meta):
        h, t = hashes(peaks(y16)); cid = len(self.meta); self.meta.append(meta)
        self.H = np.r_[self.H, h]; self.T = np.r_[self.T, t]; self.C = np.r_[self.C, np.full(len(h), cid)]
    def finalize(self, max_bucket=50):
        o = np.argsort(self.H, kind="stable"); self.H, self.T, self.C = self.H[o], self.T[o], self.C[o]
        u, inv, cnt = np.unique(self.H, return_inverse=True, return_counts=True)
        keep = cnt[inv] <= max_bucket  # drop overly common hashes
        self.H, self.T, self.C = self.H[keep], self.T[keep], self.C[keep]
    def save(self, p): pickle.dump(self, open(p, "wb"))
    @staticmethod
    def load(p): return pickle.load(open(p, "rb"))
    def match(self, y16, dq=2):
        """Return (best_votes, clip_meta) for an audio buffer (16 kHz mono)."""
        self.last_tail_s = 99; h, t = hashes(peaks(y16))
        if not len(h) or not len(self.H): return 0, None
        lo = np.searchsorted(self.H, h, "left"); hi = np.searchsorted(self.H, h, "right")
        n = hi - lo; sel = n > 0
        if not sel.any(): return 0, None
        qi = np.repeat(np.nonzero(sel)[0], n[sel])
        li = np.concatenate([np.arange(a, b) for a, b in zip(lo[sel], hi[sel])])
        off = (self.T[li] - t[qi]) // dq; key = self.C[li] * 100000 + off + 50000
        k, c = np.unique(key, return_counts=True); j = c.argmax()
        tq = t[qi][key == k[j]]  # query frames that agree with the winning clip/offset
        self.last_tail_s = (len(y16) / 16000) - (tq.max() + DTMAX) / FPS  # s between last matched landmark and buffer end
        return int(c[j]), self.meta[int(k[j] // 100000)]
    def active(self, y16, min_votes=15, max_tail_s=1.5):
        """True if the buffer's most recent audio matches a known ad."""
        self.last_tail_s = 99; v, m = self.match(y16)
        return (v >= min_votes and self.last_tail_s <= max_tail_s), v, m
