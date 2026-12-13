"""Runtime detector: predict(audio_16k_mono_chunk) -> p_ad, plus causal smoothing + hysteresis state machine."""
import numpy as np, pickle, collections, os
from common import SR, WIN, light_feats, data_path
HERE = os.path.dirname(os.path.abspath(__file__))

class Model:
    def __init__(self, path=None):
        path = path or data_path("models", "ad_clf.pkl", seed="models/ad_clf.pkl")
        self.m = pickle.load(open(path, "rb"))   # dict(kind, scaler, clf, cfg)
        self.cfg = self.m["cfg"]; self.panns = None
        if self.m["kind"].startswith("panns"):
            from common import Panns; self.panns = Panns(threads=int(os.environ.get("TORCH_NUM_THREADS", "2")))
    def feats(self, frames):
        if self.m["kind"] == "light": return np.stack([light_feats(f) for f in frames])
        e, c = self.panns.embed(frames)
        return np.hstack([e, c]) if self.m["kind"] == "panns_emb_clip" else e
    def predict_frames(self, frames):
        X = self.m["scaler"].transform(self.feats(frames)); return self.m["clf"].predict_proba(X)[:, 1]
    def predict(self, chunk):
        """chunk: float32 16 kHz mono, uses the last 2 s. Returns p_ad of that frame."""
        n = int(SR * WIN); x = np.asarray(chunk, np.float32)[-n:]
        if len(x) < n: x = np.pad(x, (n - len(x), 0))
        return float(self.predict_frames(x[None])[0])

class Hysteresis:
    """Causal smoothing (mean of last `smooth` p's) -> enter ad after `enter_s` s above thr_on,
    leave after `exit_s` s below thr_off. A fingerprint match forces ad for `fp_hold` s."""
    def __init__(self, thr_on, thr_off, smooth=7, enter_s=2, exit_s=4, fp_hold=4):
        self.thr_on, self.thr_off, self.enter_s, self.exit_s, self.fp_hold = thr_on, thr_off, enter_s, exit_s, fp_hold
        self.buf = collections.deque(maxlen=smooth); self.state = "content"; self.cnt = 0; self.fp_left = 0
    def step(self, p, fp_match=False):
        self.buf.append(p); ps = float(np.mean(self.buf))
        if fp_match: self.fp_left = self.fp_hold
        forced = self.fp_left > 0; self.fp_left = max(0, self.fp_left - 1)
        if self.state == "content":
            self.cnt = self.cnt + 1 if (ps >= self.thr_on or forced) else 0
            if forced or self.cnt >= self.enter_s: self.state, self.cnt = "ad", 0
        else:
            self.cnt = self.cnt + 1 if (ps < self.thr_off and not forced) else 0
            if self.cnt >= self.exit_s: self.state, self.cnt = "content", 0
        return self.state, ps
