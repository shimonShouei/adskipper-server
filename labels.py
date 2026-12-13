"""Per-second truth arrays. Silver: 1=ad, 0=not_ad, -1=excluded/unlabeled. Gold: 1=ad, 0=content, -1=ignored (103FM connect pre-roll)."""
import numpy as np, pandas as pd
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
SILVER = os.path.join(_HERE, "data", "labels", "silver_all.csv"); GOLD = os.path.join(_HERE, "data", "labels", "gold_hour1_v2.csv")
STEMS = ["103fm_2026-11-04_1700","103fm_2026-11-05_0816","glz_2026-11-05_0816","glz_2026-11-05_1800","kan_bet_2026-11-05_1100"]
def _paint(n, rows, val, arr):
    for s, e in rows:
        a, b = int(round(s * 10)), int(round(e * 10)); arr[max(a, 0):min(b, n)] = val
def silver_decis(stem, n_sec):
    """returns label per 0.1 s (for overlap computations)."""
    d = pd.read_csv(SILVER); d = d[d.stem == stem]; n = n_sec * 10; y = np.full(n, -1, np.int8)
    tr = d[d.use == "train"]
    _paint(n, zip(tr[tr.binary == "not_ad"].start, tr[tr.binary == "not_ad"].end), 0, y)
    _paint(n, zip(tr[tr.binary == "ad"].start, tr[tr.binary == "ad"].end), 1, y)
    ex = d[d.use != "train"]; _paint(n, zip(ex.start, ex.end), -1, y)
    return y
def gold_decis(n_sec):
    g = pd.read_csv(GOLD); n = n_sec * 10; y = np.zeros(n, np.int8)
    ad = g[g.label == "ad"]; pre = ad.note.str.contains("pre-roll")
    _paint(n, zip(ad[~pre].start, ad[~pre].end), 1, y)
    _paint(n, zip(ad[pre].start - 2, ad[pre].end + 2), -1, y)  # ignore pre-roll (+-2 s)
    return y, ad[~pre].reset_index(drop=True)
def frame_labels(deci, t0, win=2.0):
    """label a frame [t0,t0+win] by its centre second; -1 if centre not cleanly labeled."""
    out = np.full(len(t0), -1, np.int8)
    for i, t in enumerate(t0):
        c = deci[int((t + win / 2 - 0.5) * 10):int((t + win / 2 + 0.5) * 10)]
        if len(c) and (c == c[0]).all(): out[i] = c[0]
    return out
def sec_labels(deci):
    """truth for each whole second (majority of its 0.1 s cells; -1 if any -1)."""
    n = len(deci) // 10; D = deci[:n * 10].reshape(n, 10)
    lab = (D == 1).sum(1) > 5; return np.where((D == -1).any(1), -1, lab.astype(np.int8))
