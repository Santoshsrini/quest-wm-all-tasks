"""Build the data for the project website in docs/ (GitHub Pages).

Reads notebooks/summary.ipynb (the three figures) and notebooks/rollouts.html (per-episode results and every
evaluation video) and writes:
  docs/img/fig{1,2,3}_*.png
  docs/videos/<task>/<method>/<episode>.mp4   (4 tasks x 3 methods x 50 episodes)
  docs/data.json                              (results tables + per-episode success/trivial flags)
The page itself (docs/index.html, style.css, app.js) is hand-written. Stdlib only; re-runnable.

Usage: python3 scripts/build_site.py
"""

import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "summary.ipynb"
ROLL = ROOT / "notebooks" / "rollouts.html"
DOCS = ROOT / "docs"

FIGS = {2: "fig1_lewm.png", 5: "fig2_vqbet.png", 7: "fig3_planning.png"}  # markdown cell -> file
TASKS = {"PushT": "pusht", "OGBench-Cube": "cube", "Two-Room": "tworoom", "DMC Reacher": "reacher"}
METHODS = {"Imitation (VQ-BeT)": "imitation", "Planning (LeWM + CEM)": "cem", "Both (ours)": "ours"}
PLANS = {"imitation": [0, 0, 0, 0], "cem": [9000, 3000, 3000, 3000], "ours": [256, 256, 256, 256]}


def js_object(src: str, name: str) -> dict:
    """Parse `const ..., NAME = {...}` written by json.dumps in rollouts.html."""
    start = src.index(name + " = ") + len(name) + 3
    obj, _ = json.JSONDecoder().raw_decode(src, start)
    return obj


def main():
    (DOCS / "img").mkdir(parents=True, exist_ok=True)
    nb = json.loads(NB.read_text())
    for cell, fname in FIGS.items():
        m = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", "".join(nb["cells"][cell]["source"]))
        (DOCS / "img" / fname).write_bytes(base64.b64decode(m.group(1)))

    src = ROLL.read_text()
    data, videos = js_object(src, "DATA"), js_object(src, "V")
    out = {"tasks": [], "methods": list(METHODS.values()), "method_names": list(METHODS.keys())}
    n_files = 0
    for t_idx, (task, slug) in enumerate(TASKS.items()):
        d = data[task]
        has_trivial = any(d["trivial"]) or task != "PushT"
        rows = {}
        for m_idx, (mname, mslug) in enumerate(METHODS.items()):
            succ = d["succ"][m_idx]
            folder = DOCS / "videos" / slug / mslug
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(d["n"]):
                b64 = videos.get(f"{task}|{mname}|{i}")
                if b64:
                    (folder / f"{i}.mp4").write_bytes(base64.b64decode(b64))
                    n_files += 1
            nontriv = [s for s, tr in zip(succ, d["trivial"]) if not tr]
            rows[mslug] = {
                "success": [int(s) for s in succ],
                "rate": round(100 * sum(succ) / d["n"]),
                "nontrivial": f"{sum(nontriv)}/{len(nontriv)}" if has_trivial else None,
                "plans": PLANS[mslug][t_idx],
            }
        out["tasks"].append({"name": task, "slug": slug, "n": d["n"],
                             "trivial": [int(x) for x in d["trivial"]] if has_trivial else None,
                             "methods": rows})
        print(f"{task:13s} " + "  ".join(f"{m} {rows[m]['rate']}%" for m in rows))
    (DOCS / "data.json").write_text(json.dumps(out, separators=(",", ":")))
    (DOCS / ".nojekyll").write_text("")
    print(f"{n_files} videos, figures: {', '.join(FIGS.values())}")


if __name__ == "__main__":
    main()
