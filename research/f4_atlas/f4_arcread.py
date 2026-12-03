"""Every arc of the oxitic map that meets the domain, read once at its middle (exactspec's classify): which shape a
seed there makes. The reading of the line curves (a4_seedsolve) missed whole stretches of some lines (tatbitutic's
in the base mirror, on the Q side); f4_curved labels every arc whose own reading is a line from this.
Saved in batches to exact/f4_arcread_<group>.pkl (index of the arc -> key), so a stopped run goes on where it was.
(python f4_arcread.py oxitic [full])"""
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "a4_atlas"))
from datapath import DP  # noqa: E402


def main(group="oxitic", domain="", batch=800):
    import exactspec
    from a4_dbview import Domain, DomainFull
    SP, D = exactspec.get(group), (DomainFull if domain == "full" else Domain)(group)
    X = pickle.load(open(DP(f"a4_pieces_{group}_exact.pkl"), "rb"))
    out_path = os.path.join(HERE, "exact", f"f4_arcread_{group}.pkl")
    got = pickle.load(open(out_path, "rb")) if os.path.exists(out_path) else {}
    todo = [i for i, sg in enumerate(X["segments"])
            if i not in got and D.inside_rows(np.asarray(sg["pts"], float), 1e-9).any()]
    print(f"{group}: {len(got)} arcs read before, {len(todo)} to read", flush=True)
    for s in range(0, len(todo), batch):
        t = time.time()
        ids = todo[s:s + batch]
        r = SP.classify([np.asarray(X["segments"][i]["pts"], float)[len(X["segments"][i]["pts"]) // 2] for i in ids],
                        tol=1e-7)
        got.update(zip(ids, r))
        pickle.dump(got, open(out_path + ".tmp", "wb"))
        os.replace(out_path + ".tmp", out_path)
        print(f"  {min(s + batch, len(todo))}/{len(todo)} ({time.time() - t:.0f}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:3] or ["oxitic"]))       # (python f4_arcread.py oxitic full: the arcs of the full domain too)
