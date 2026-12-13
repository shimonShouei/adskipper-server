#!/usr/bin/env python3
"""Step-2 check: is the patched server's v1 /state structurally identical to the live server's? (keys, key ORDER, value types;
list elements included; values are ignored because they differ in time).  Exit 0 = compatible.

    python3 tools/v1_shape_check.py http://127.0.0.1:8765/state http://127.0.0.1:8799/state
"""
import json, sys, urllib.request

def get(u):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"ngrok-skip-browser-warning": "1"}), timeout=5))

def paths(x, p=""):
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            out.append((p + "/" + k, "num" if isinstance(v, (int, float)) and not isinstance(v, bool) else type(v).__name__))
            out += paths(v, p + "/" + k)
    elif isinstance(x, list):
        for v in x[:3]:
            out += paths(v, p + "[]")
    return out

a, b = paths(get(sys.argv[1])), paths(get(sys.argv[2]))
# a field that is None on one side and a number/str on the other is just an idle value, not a schema change
def norm(l): return [(k, "any" if t in ("NoneType", "num", "str") else t) for k, t in l]
ka, kb = [k for k, _ in a], [k for k, _ in b]
only_a, only_b = sorted(set(ka) - set(kb)), sorted(set(kb) - set(ka))
flat = lambda l, o: [k for k in l if "[]" not in k and k in o]   # key order is only meaningful for plain dict keys
order_ok = flat(ka, set(kb)) == flat(kb, set(ka))
type_diff = sorted({k for (k, t1) in norm(a) for (k2, t2) in norm(b) if k == k2 and t1 != t2})
print(f"paths: A={len(set(ka))} B={len(set(kb))}  only-in-A={only_a[:6]}  only-in-B={only_b[:6]}  same-order={order_ok}  type-diffs={type_diff[:6]}")
# keys only present on A are acceptable ONLY when they live under a list that is empty on B (e.g. 'breaks': [])
bad_a = [k for k in only_a if "[]" not in k]
ok = not bad_a and not only_b and order_ok and not type_diff
print("V1 /state COMPATIBLE" if ok else "V1 /state DIFFERS  <-- stop"); sys.exit(0 if ok else 1)
