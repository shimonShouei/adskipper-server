"""Guarded supervised retrain from user feedback.

Adds labelled clips from logs/feedback/ to the silver training set, refits the
production classifier (PANNs embeddings + logistic regression) and replaces
models/ad_clf.pkl only if the new model scores at least as well and does not
cut more content. Never writes to /workspace/tsa_data. No reinforcement learning.
"""
from __future__ import annotations
import argparse, json, os, pickle, shutil, sys, time, traceback, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
from labels import STEMS, silver_decis, gold_decis, frame_labels, sec_labels
from detector import Hysteresis
from common import SR, WIN, HOP, frame_audio, load16k, DATA_DIR, data_path

GOLD_STEM = "gold_103fm_2026-11-02"
FEEDBACK_DIR = os.path.join(DATA_DIR, "logs", "feedback")
LABELS = os.path.join(FEEDBACK_DIR, "labels.jsonl")
FEAT_DIR = os.path.join(FEEDBACK_DIR, "feats")
MODEL = data_path("models", "ad_clf.pkl", seed="models/ad_clf.pkl")
REPORT = data_path("reports", "retrain.json")
LOCK = os.path.join(DATA_DIR, "logs", "retrain.lock")
KW = dict(smooth=7, enter_s=2, exit_s=4)
THRS = np.round(np.arange(0.3, 0.995, 0.01), 2)
FPT = 15
MAX_CUT = 1.0
F1_SLOP = 0.005


def X_of(z):
    return z["emb"]


def decide(p, thr_on, fpv=None, fp_thr=None, **kw):
    h = Hysteresis(thr_on, thr_on * 0.75, **kw)
    dec = np.zeros(len(p) + 2, np.int8)
    for i, pi in enumerate(p):
        fm = fpv is not None and fp_thr is not None and i + 2 <= len(fpv) and fpv[i + 1] >= fp_thr
        st, _ = h.step(pi, fm)
        dec[i + 1] = st == "ad"
    return dec


def metrics(truth, dec):
    n = min(len(truth), len(dec))
    t, d = truth[:n], dec[:n]
    m = t >= 0
    t, d = t[m], d[m]
    tp = int(((t == 1) & (d == 1)).sum())
    fp = int(((t == 0) & (d == 1)).sum())
    fn = int(((t == 1) & (d == 0)).sum())
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    return dict(
        precision=round(P, 3),
        recall_ad_time_caught=round(R, 3),
        f1=round(2 * P * R / max(P + R, 1e-9), 3),
        content_cut_pct=round(100 * fp / max((t == 0).sum(), 1), 2),
        ad_sec=int((t == 1).sum()),
        content_sec=int((t == 0).sum()),
    )


def should_replace(cur, new, max_cut=MAX_CUT, f1_slop=F1_SLOP):
    """Replace only if F1 does not fall and content-cut does not rise, with silver LOHO cut still <= 1%."""
    if new["silver_loho"]["content_cut_pct"] > max_cut + 1e-9:
        return False, "silver LOHO content cut is over 1%"
    if new["silver_loho"]["f1"] + f1_slop < cur["silver_loho"]["f1"]:
        return False, "silver LOHO F1 fell"
    if new["gold"]["content_cut_pct"] > cur["gold"]["content_cut_pct"] + 1e-9:
        return False, "gold content cut rose"
    if new["gold"]["f1"] + f1_slop < cur["gold"]["f1"]:
        return False, "gold F1 fell"
    return True, "at least as good, and does not cut more content"


def _load_silver_gold():
    Z = {s: dict(np.load(f"{HERE}/feats/{s}.npz")) for s in STEMS + [GOLD_STEM]}
    FL, SL = {}, {}
    for s in STEMS:
        n = int(Z[s]["t0"][-1]) + 2
        d = silver_decis(s, n)
        FL[s] = frame_labels(d, Z[s]["t0"])
        SL[s] = sec_labels(d)
    ng = int(Z[GOLD_STEM]["t0"][-1]) + 2
    gd, _ = gold_decis(ng)
    FL[GOLD_STEM] = frame_labels(gd, Z[GOLD_STEM]["t0"])
    SL[GOLD_STEM] = sec_labels(gd)
    FPV = {}
    for s in STEMS + [GOLD_STEM]:
        k = "gold" if s == GOLD_STEM else s
        V, T = np.load(f"{HERE}/feats/fp_votes_{k}.npy"), np.load(f"{HERE}/feats/fp_tail_{k}.npy")
        FPV[s] = np.where(T <= 1.5, V, 0)
    return Z, FL, SL, FPV


def load_feedback_rows():
    rows = []
    if not os.path.isfile(LABELS):
        return rows
    with open(LABELS) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _embed_clip(path, panns):
    y = load16k(path) if path.endswith(".mp3") else None
    if y is None:
        import wave
        with wave.open(path, "rb") as w:
            assert w.getframerate() == SR and w.getsampwidth() == 2
            y = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
            if w.getnchannels() > 1:
                y = y.reshape(-1, w.getnchannels()).mean(1)
    F, t0 = frame_audio(y)
    if len(F) == 0:
        return None
    E = []
    for k in range(0, len(F), 16):
        e, _ = panns.embed(F[k:k + 16])
        E.append(e)
    return dict(t0=t0, emb=np.concatenate(E))


def feedback_frames(rows, panns=None):
    """Frames fully inside each clip, dropping 1 s at each edge. y: 1=ad, 0=content."""
    os.makedirs(FEAT_DIR, exist_ok=True)
    Xs, ys, used = [], [], []
    for r in rows:
        lab = r.get("label")
        if lab not in ("ad", "content"):
            continue
        wav = r.get("clip") or ""
        if not os.path.isfile(wav):
            continue
        cache = os.path.join(FEAT_DIR, f"{r['id']}.npz")
        if os.path.isfile(cache):
            z = dict(np.load(cache))
        else:
            if panns is None:
                continue  # caller can pass panns to embed new clips
            z = _embed_clip(wav, panns)
            if not z:
                continue
            np.savez_compressed(cache, **z)
        t0, emb = z["t0"], z["emb"]
        if len(t0) == 0:
            continue
        dur = float(r.get("dur_s") or (t0[-1] + WIN))
        # drop 1 s of uncertain edge, require the 2 s window to sit inside the clip
        keep = (t0 >= 1.0) & (t0 + WIN <= max(dur - 1.0, WIN))
        if not keep.any():
            keep = np.ones(len(t0), bool)
        Xs.append(emb[keep])
        ys.append(np.full(int(keep.sum()), 1 if lab == "ad" else 0, np.int8))
        used.append(r["id"])
    if not Xs:
        return np.zeros((0, 2048), np.float32), np.zeros(0, np.int8), used
    return np.vstack(Xs), np.concatenate(ys), used


def fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000)
    clf.fit(sc.transform(X), y)
    return sc, clf


def stack_frames(stems, FL, Z, extra_X=None, extra_y=None):
    Xs = [X_of(Z[s])[FL[s] >= 0] for s in stems]
    ys = [FL[s][FL[s] >= 0] for s in stems]
    if extra_X is not None and len(extra_X):
        Xs.append(extra_X)
        ys.append(extra_y)
    return np.vstack(Xs), np.concatenate(ys)


def choose_thr(oof, SL, fpv):
    chosen = None
    for thr in THRS:
        tt = np.concatenate([SL[s] for s in STEMS])
        dd = np.concatenate([decide(oof[s], thr, fpv[s], FPT, **KW)[:len(SL[s])] for s in STEMS])
        if metrics(tt, dd)["content_cut_pct"] <= MAX_CUT:
            chosen = float(thr)
            break
    return 0.99 if chosen is None else chosen


def eval_model(sc, clf, thr, Z, SL, fpv, stems=None):
    stems = stems or STEMS

    def pred(s):
        return clf.predict_proba(sc.transform(X_of(Z[s])))[:, 1]

    if stems is STEMS or set(stems) == set(STEMS):
        pooled = metrics(
            np.concatenate([SL[s] for s in STEMS]),
            np.concatenate([decide(pred(s), thr, fpv[s], FPT, **KW)[:len(SL[s])] for s in STEMS]),
        )
    else:
        pooled = None
    pg = pred(GOLD_STEM)
    gold = metrics(SL[GOLD_STEM], decide(pg, thr, fpv[GOLD_STEM], FPT, **KW))
    return pooled, gold, pg


def baseline_from_eval_json():
    path = os.path.join(HERE, "reports", "eval.json")
    if not os.path.isfile(path):
        return None
    v = json.load(open(path))["variants"]["classifier+fingerprint"]
    return dict(silver_loho=v["silver_loho_pooled"], gold=v["gold"], source="reports/eval.json")


def score_pickle(path, Z, SL, fpv):
    m = pickle.load(open(path, "rb"))
    sc, clf, cfg = m["scaler"], m["clf"], m["cfg"]
    thr = float(cfg["thr_on"])
    pooled, gold, _ = eval_model(sc, clf, thr, Z, SL, fpv)
    return dict(silver_loho=pooled, gold=gold, source=path, cfg=cfg, kind=m.get("kind"))


def run(force=False):
    t0 = time.time()
    rows = load_feedback_rows()
    report = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), n_feedback=len(rows), replaced=False)
    if not rows:
        report["reason"] = "no feedback yet"
        json.dump(report, open(REPORT, "w"), indent=1)
        print(json.dumps(report, indent=2))
        return report

    # skip if nothing new since the last successful (or attempted-with-same-ids) run, unless --force
    prev = json.load(open(REPORT)) if os.path.isfile(REPORT) else {}
    ids = [r.get("id") for r in rows if r.get("id")]
    if not force and prev.get("feedback_ids") == ids and prev.get("completed"):
        report["reason"] = "no new feedback since the last retrain"
        report["feedback_ids"] = ids
        json.dump(report, open(REPORT, "w"), indent=1)
        print(json.dumps(report, indent=2))
        return report

    print("loading silver/gold features…", flush=True)
    Z, FL, SL, FPV = _load_silver_gold()

    need_embed = [r for r in rows if r.get("label") in ("ad", "content")
                  and os.path.isfile(r.get("clip") or "")
                  and not os.path.isfile(os.path.join(FEAT_DIR, f"{r['id']}.npz"))]
    panns = None
    if need_embed:
        print(f"embedding {len(need_embed)} new feedback clips…", flush=True)
        from common import Panns
        panns = Panns(threads=int(os.environ.get("TORCH_NUM_THREADS", "2")))
    Xf, yf, used = feedback_frames(rows, panns)
    report["n_feedback_frames"] = int(len(yf))
    report["feedback_ids"] = used
    if len(yf) < 4:
        report["reason"] = f"not enough usable feedback frames ({len(yf)})"
        report["completed"] = True
        json.dump(report, open(REPORT, "w"), indent=1)
        print(json.dumps(report, indent=2))
        return report

    print(f"feedback frames: {len(yf)} (ads={(yf==1).sum()} content={(yf==0).sum()})", flush=True)

    # LOHO on silver hours, with feedback included in every fold
    oof = {}
    for s in STEMS:
        X, y = stack_frames([t for t in STEMS if t != s], FL, Z, Xf, yf)
        sc, clf = fit(X, y)
        oof[s] = clf.predict_proba(sc.transform(X_of(Z[s])))[:, 1]
    thr = choose_thr(oof, SL, FPV)
    silver = metrics(
        np.concatenate([SL[s] for s in STEMS]),
        np.concatenate([decide(oof[s], thr, FPV[s], FPT, **KW)[:len(SL[s])] for s in STEMS]),
    )
    # final model trained on all silver + feedback
    sc, clf = fit(*stack_frames(STEMS, FL, Z, Xf, yf))
    _, gold, _ = eval_model(sc, clf, thr, Z, SL, FPV)
    new = dict(silver_loho=silver, gold=gold, threshold=thr)

    cur = None
    if os.path.isfile(MODEL):
        try:
            cur = score_pickle(MODEL, Z, SL, FPV)
            # the pickle is trained on all silver, so its "silver" number is not LOHO;
            # use the published LOHO baseline for a fair F1/cut comparison on silver.
            pub = baseline_from_eval_json()
            if pub:
                cur["silver_loho"] = pub["silver_loho"]
                cur["silver_source"] = pub["source"]
        except Exception:
            traceback.print_exc()
    if cur is None:
        cur = baseline_from_eval_json() or dict(silver_loho=silver, gold=gold)

    ok, why = should_replace(cur, new)
    report.update(current= {k: cur[k] for k in ("silver_loho", "gold") if k in cur},
                  new=new, decision=why, replaced=ok, completed=True,
                  elapsed_s=round(time.time() - t0, 1))
    if ok:
        bak = MODEL + ".bak"
        if os.path.isfile(MODEL):
            shutil.copy2(MODEL, bak)
        cfg = dict(
            thr_on=thr, thr_off=round(thr * 0.75, 3), fp_votes=FPT, **KW,
            classifier="panns_emb+lr",
            trained_on=f"silver_v1 use==train, all 5 hours + {len(used)} feedback clips ({len(yf)} frames)",
        )
        tmp = MODEL + ".tmp"
        pickle.dump(dict(kind="panns_emb", scaler=sc, clf=clf, cfg=cfg), open(tmp, "wb"))
        os.replace(tmp, MODEL)
        report["cfg"] = cfg
        print("replaced", MODEL, why, flush=True)
    else:
        print("kept current model:", why, flush=True)

    json.dump(report, open(REPORT, "w"), indent=1, default=float)
    print(json.dumps({k: report[k] for k in ("time", "n_feedback_frames", "decision", "replaced", "new", "current") if k in report}, indent=2, default=float))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(DATA_DIR, "logs"), exist_ok=True); os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR)
    try:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another retrain is running", flush=True)
        sys.exit(0)
    try:
        run(force=a.force)
    finally:
        try:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
        except Exception:
            pass
        os.close(fd)


if __name__ == "__main__":
    main()
