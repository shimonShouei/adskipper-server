"""Shadow-mode check: poll two servers' state every 2 s and measure how often they agree, per station.

    python -I compare_state.py --a https://adskipper-laptop.taila4275b.ts.net/state \
                               --b https://api.example.com/v2/state --hours 24 --out shadow.csv

Go criteria (doc, step 6): agreement >= 98% per station, and no run where B says "ad" while A says
"content" for longer than one smoothing window. Edit normalize() if your v1 /state looks different.
"""
import argparse
import csv
import json
import time
import urllib.request
from collections import defaultdict

POLL_S = 2.0


def fetch(url: str):
    req = urllib.request.Request(url, headers={"ngrok-skip-browser-warning": "1",
                                               "User-Agent": "adskipper-shadow/1"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


def normalize(payload) -> dict:
    """Return {station: (status, since)} with status 'ad' | 'content' | 'unknown'.

    v2: {"schema":2,"stations":{id:{"status","since",...}}}
    v1 (server.py snapshot()): {"stations":{id:{"state":"ad"|"content"|"offline","online":bool,"warming_up":bool,"since":float,...}}}
    """
    out = {}
    if isinstance(payload, dict) and payload.get("schema") == 2:
        for k, v in payload["stations"].items():
            out[k] = (v["status"], v.get("since"))
        return out
    for name, v in (payload.get("stations") or {}).items():
        state = v.get("state")
        if not v.get("online", True) or v.get("warming_up") or state not in ("ad", "content"):
            out[name] = ("unknown", v.get("since"))   # offline / connect pre-roll: v1 says "content" but nobody should act on it
        else:
            out[name] = (state, v.get("since"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="reference server (current production)")
    ap.add_argument("--b", required=True, help="candidate server")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--out", default="shadow.csv")
    args = ap.parse_args()

    ev = {"a": defaultdict(dict), "b": defaultdict(dict)}   # station -> {since: status}: each server's own transition stamps
    agree, total = defaultdict(int), defaultdict(int)
    b_cuts = defaultdict(float)       # seconds B says ad while A says content (would cut content)
    longest_cut = defaultdict(float)
    run = defaultdict(float)
    end = time.time() + args.hours * 3600

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "station", "a", "b", "a_since", "b_since"])
        while time.time() < end:
            t0 = time.time()
            try:
                a, b = normalize(fetch(args.a)), normalize(fetch(args.b))
            except Exception as e:
                print("poll error:", e)
                time.sleep(POLL_S)
                continue
            for st in sorted(set(a) & set(b)):
                (sa, xa), (sb, xb) = a[st], b[st]
                w.writerow([round(t0, 1), st, sa, sb, xa, xb])
                if sa != "unknown" and xa: ev["a"][st][round(xa, 1)] = sa
                if sb != "unknown" and xb: ev["b"][st][round(xb, 1)] = sb
                if "unknown" in (sa, sb):
                    run[st] = 0
                    continue
                total[st] += 1
                agree[st] += sa == sb
                if sb == "ad" and sa == "content":
                    b_cuts[st] += POLL_S
                    run[st] += POLL_S
                    longest_cut[st] = max(longest_cut[st], run[st])
                else:
                    run[st] = 0
            f.flush()
            time.sleep(max(0.0, POLL_S - (time.time() - t0)))

    for st in sorted(total):
        pct = 100 * agree[st] / max(total[st], 1)
        # decision lag: for every transition A stamped, the nearest same-status transition B stamped within 30 s.
        # Both servers back-date `since` the same way (server.py AD/CONTENT_BACKDATE_S), so this is B's lag behind A, not polling noise.
        lags = []
        for xa, status in ev["a"][st].items():
            cand = [xb - xa for xb, s2 in ev["b"][st].items() if s2 == status and abs(xb - xa) <= 30]
            if cand: lags.append(min(cand, key=abs))
        lags.sort()
        lag = "n/a (no matched transitions)" if not lags else \
            f"p50={lags[len(lags)//2]:+.1f}s p95|abs|={sorted(map(abs, lags))[max(0, int(0.95*len(lags))-1)]:.1f}s n={len(lags)}"
        print(f"{st:8s} agreement={pct:5.1f}%  B-ad/A-content={b_cuts[st]:.0f}s  longest={longest_cut[st]:.0f}s  decision-lag B-A: {lag}")


if __name__ == "__main__":
    main()
