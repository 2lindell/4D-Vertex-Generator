"""The exact steps for each sheet (GUIDE 1.2-1.5), run in order and resumable: curves (a4_curves: Singular, every pair
of surfaces, its cache saved after every pair), arcs (a4_arcs), faces (a4_exactmap). Each runs as its own process in
../a4_atlas, with the sheet's group name; the spec and the files' places come from the definition through
exactspec.get and datapath.DP (symmap.hooks). A step whose output exists is skipped unless forced; a step stopped
part-way (a background job's 2-hour limit) picks up from its cache when run again.

    run(S, sheets, steps=("curves", "arcs", "faces"), force=False)
    status(S)     -> {sheet: {step: done?, "pairs": n done / of}}
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from .definition import RESEARCH

A4 = os.path.join(RESEARCH, "a4_atlas")
STEPS = {"curves": "a4_curves.py", "arcs": "a4_arcs.py", "faces": "a4_exactmap.py"}


def _dp(name):
    if A4 not in sys.path:
        sys.path.insert(0, A4)
    from datapath import DP
    return DP(name)


def output(step, group):
    return {"curves": _dp(f"a4_curves_{group}.json"), "arcs": _dp(f"a4_arcs_{group}.pkl"),
            "faces": _dp(f"a4_exactmap_{group}.pkl")}[step]


def done(step, group):
    p = output(step, group)
    return os.path.exists(p) or os.path.exists(p + ".gz") or os.path.exists(p + ".gz.part0")
    # (a gzipped copy kept in git where the file is over GitHub's limit: the curves, and ixoic sheets 5 and 9's
    #  faces; split into parts where even that is over it: ixoic sheet 9's faces)


def status(S):
    out = {}
    for i, g in enumerate(S.sheets):
        st = {s: done(s, g) for s in STEPS}
        try:
            c = json.load(open(_dp(f"a4_curves_{g}_pairs.json")))
            st["pairs done"] = len(c.get("pairs", {}))
        except (FileNotFoundError, ValueError):
            pass
        out[i] = st
    return out


def run(S, sheets=None, steps=tuple(STEPS), force=False, log=print):
    sheets = list(range(len(S.sheets))) if sheets is None else list(sheets)
    os.makedirs(os.path.join(S.out_dir, "logs"), exist_ok=True)
    for i in sheets:
        g = S.sheets[i]
        for st in steps:
            if done(st, g) and not force:
                log(f"{g}: {st} done")
                continue
            lp = os.path.join(S.out_dir, "logs", f"{g}_{st}.log")
            log(f"{g}: {st} (log {lp})")
            with open(lp, "a") as fh:
                r = subprocess.run([sys.executable, "-u", STEPS[st], g], cwd=A4, stdout=fh, stderr=subprocess.STDOUT)
            if r.returncode != 0 or not done(st, g):
                raise RuntimeError(f"{g}: {st} failed (exit {r.returncode}); see {lp}")
