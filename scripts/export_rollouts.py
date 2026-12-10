"""Collect eval rollout videos for a website: per task, per method, success / failure.

Reads finished eval folders (nothing is re-run). Each folder <results>/<tag>/ holds result.json and
env_<i>.mp4 (panels: agent | dataset | goal); result.json's episode_successes[i] says whether env i
reached its goal. All methods of a task share the same 50 start/goal pairs, so env_<i> is the same
task for every method.

Output (default MyDrive/quest_wm_website):
  <out>/<task>/<tag>/success/env_<i>.mp4     up to --n_success per method (non-trivial episodes first)
  <out>/<task>/<tag>/failure/env_<i>.mp4     up to --n_failure per method
  <out>/<task>/compare/env_<i>/<tag>.mp4     same episode for every method, where the methods disagree
                                             (e.g. prior succeeds, CEM fails), up to --n_compare episodes
  <out>/<task>/manifest.json                 every exported clip: method, episode, success, trivial, path
  <out>/index.html                           a plain gallery of all exported tasks (rebuilt on every run)

Usage (Colab, Drive mounted):
  python scripts/export_rollouts.py --task cube
  python scripts/export_rollouts.py --task reacher --methods cem_300x10 vqbet_policy prior64_ref3 --n_success 4
  python scripts/export_rollouts.py --task pusht --results /content/drive/MyDrive/quest_wm/results \
      --methods <tag> <tag>
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

DRIVE = "/content/drive/MyDrive"
RESULTS = {  # default eval results folder per task
    "pusht": f"{DRIVE}/quest_wm/results",
    "cube": f"{DRIVE}/quest_wm_cube/results",
    "tworoom": f"{DRIVE}/quest_wm_tworoom/results",
    "reacher": f"{DRIVE}/quest_wm_reacher/results",
}
TASK_NAMES = {"pusht": "PushT", "cube": "OGBench-Cube", "tworoom": "Two-Room", "reacher": "DMC Reacher"}
METHOD_NAMES = {
    "random": "Random",
    "cem_300x10": "LeWM + CEM",
    "cem_300x30": "LeWM + CEM",
    "vqbet_policy": "VQ-BeT policy",
    "prior64_ref3": "VQ-BeT prior + LeWM",
}
DEFAULT_ORDER = ["cem_300x10", "cem_300x30", "vqbet_policy", "prior64_ref3", "random"]


def load_results(results: Path, methods: list[str] | None) -> dict[str, dict]:
    if not methods:  # every finished eval in the folder, known methods first
        found = sorted(p.parent.name for p in results.glob("*/result.json"))
        methods = [m for m in DEFAULT_ORDER if m in found] + [m for m in found if m not in DEFAULT_ORDER]
    out = {}
    for m in methods:
        f = results / m / "result.json"
        if not f.exists():
            raise SystemExit(f"no {f}: run that eval first, or pick --methods from "
                             f"{sorted(p.parent.name for p in results.glob('*/result.json'))}")
        out[m] = json.loads(f.read_text())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(RESULTS))
    ap.add_argument("--results", default=None, help="eval results folder (default: the task's Drive folder)")
    ap.add_argument("--methods", nargs="*", default=None, help="eval tags (default: all finished evals)")
    ap.add_argument("--n_success", type=int, default=3)
    ap.add_argument("--n_failure", type=int, default=2)
    ap.add_argument("--n_compare", type=int, default=3, help="episodes where the methods disagree")
    ap.add_argument("--out_dir", default=f"{DRIVE}/quest_wm_website")
    args = ap.parse_args()

    results = Path(args.results or RESULTS[args.task])
    res = load_results(results, args.methods)
    n_eps = len(next(iter(res.values()))["metrics"]["episode_successes"])
    trivial = next((r["episode_trivial"] for r in res.values() if "episode_trivial" in r), [False] * n_eps)
    succ = {m: [bool(s) for s in r["metrics"]["episode_successes"]] for m, r in res.items()}
    assert all(len(s) == n_eps for s in succ.values()), "evals have different episode counts"

    out = Path(args.out_dir) / args.task
    if out.exists():
        shutil.rmtree(out)  # re-export cleanly; only this task's export folder is touched
    clips = []

    def copy(m: str, i: int, dst: Path, group: str) -> None:
        src = results / m / f"env_{i}.mp4"
        if not src.exists():
            print(f"  missing {src} (eval run with --no_video?)")
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        clips.append({"task": args.task, "method": m, "method_name": METHOD_NAMES.get(m, m), "episode": i,
                      "success": succ[m][i], "trivial": bool(trivial[i]), "group": group,
                      "path": str(dst.relative_to(out.parent))})

    for m in res:
        # successes: non-trivial episodes first (a trivial start is solved by doing nothing)
        ok = [i for i in range(n_eps) if succ[m][i] and not trivial[i]] + \
             [i for i in range(n_eps) if succ[m][i] and trivial[i]]
        bad = [i for i in range(n_eps) if not succ[m][i]]
        for i in ok[:args.n_success]:
            copy(m, i, out / m / "success" / f"env_{i}.mp4", "success")
        for i in bad[:args.n_failure]:
            copy(m, i, out / m / "failure" / f"env_{i}.mp4", "failure")
        print(f"{METHOD_NAMES.get(m, m):22s} ({m}): {sum(succ[m])}/{n_eps} solved | exported "
              f"{min(len(ok), args.n_success)} success, {min(len(bad), args.n_failure)} failure")

    # episodes where the methods disagree; most informative first (fewest methods succeed, but at least one)
    learned = [m for m in res if m != "random"] or list(res)
    mixed = [i for i in range(n_eps) if not trivial[i] and 0 < sum(succ[m][i] for m in learned) < len(learned)]
    mixed.sort(key=lambda i: sum(succ[m][i] for m in learned))
    for i in mixed[:args.n_compare]:
        for m in res:
            copy(m, i, out / "compare" / f"env_{i}" / f"{m}.mp4", "compare")
    print(f"compare: {len(mixed)} non-trivial episodes where {', '.join(learned)} disagree; exported "
          f"{min(len(mixed), args.n_compare)}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({
        "task": args.task, "task_name": TASK_NAMES[args.task], "methods": list(res), "n_episodes": n_eps,
        "success_rate": {m: 100.0 * sum(s) / n_eps for m, s in succ.items()}, "clips": clips}, indent=2))
    write_index(Path(args.out_dir))
    print(f"\n{len(clips)} clips -> {out}\ngallery: {Path(args.out_dir) / 'index.html'}")


def write_index(root: Path) -> None:
    """Plain gallery over every exported task (relative paths, so the folder can be uploaded as is)."""
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Rollouts</title><style>"
             "body{font-family:system-ui,sans-serif;margin:24px;color:#222}"
             "h2{margin-top:40px}h3{margin:18px 0 6px}"
             ".row{display:flex;flex-wrap:wrap;gap:12px}"
             "figure{margin:0;width:420px}video{width:100%;border-radius:6px}"
             "figcaption{font-size:13px;color:#555}.ok{color:#1a7f37}.bad{color:#b42318}"
             "</style></head><body><h1>Eval rollouts</h1>"
             "<p>Each clip: <b>agent</b> (the method) | <b>dataset</b> (recorded demonstration) | <b>goal</b>. "
             "All methods of a task share the same start/goal pairs, so episode <i>i</i> is the same task "
             "for every method.</p>"]

    def fig(c: dict) -> str:
        tag = "<span class='ok'>success</span>" if c["success"] else "<span class='bad'>failure</span>"
        return (f"<figure><video src='{html.escape(c['path'])}' controls muted loop playsinline preload='metadata'>"
                f"</video><figcaption>{html.escape(c['method_name'])}, episode {c['episode']}: {tag}"
                f"</figcaption></figure>")

    for t in [t for t in RESULTS if (root / t / "manifest.json").exists()]:
        man = json.loads((root / t / "manifest.json").read_text())
        rates = ", ".join(f"{METHOD_NAMES.get(m, m)} {r:.0f}%" for m, r in man["success_rate"].items())
        parts.append(f"<h2>{html.escape(man['task_name'])}</h2><p>Success over {man['n_episodes']} "
                     f"episodes: {html.escape(rates)}</p>")
        for m in man["methods"]:
            cs = [c for c in man["clips"] if c["method"] == m and c["group"] != "compare"]
            if cs:
                parts.append(f"<h3>{html.escape(METHOD_NAMES.get(m, m))}</h3><div class='row'>"
                             + "".join(fig(c) for c in cs) + "</div>")
        eps = sorted({c["episode"] for c in man["clips"] if c["group"] == "compare"})
        for i in eps:
            cs = [c for c in man["clips"] if c["group"] == "compare" and c["episode"] == i]
            parts.append(f"<h3>Same episode, every method: episode {i}</h3><div class='row'>"
                         + "".join(fig(c) for c in cs) + "</div>")
    parts.append("</body></html>")
    (root / "index.html").write_text("\n".join(parts))


if __name__ == "__main__":
    main()
