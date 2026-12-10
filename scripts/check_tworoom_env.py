"""Smoke test for the Two-Room setup: data, environment, success logic, pretrained LeWM.

Run on Colab after the Two-Room dataset is on local disk. Nothing is trained. Every check prints
PASS / WARN / FAIL, and the script exits non-zero if any check FAILs.

  1. dataset   h5 keys, action dim, episode stats, share of "already solved" eval starts
  2. env       swm/TwoRoom-v1 builds and resets; action / info spaces
  3. replay    _set_state / _set_goal_state from the dataset reproduces the dataset frame
  4. success   the env scores the dataset goal state as success and (most) starts as failure
  5. lewm      quentinll/lewm-tworooms loads and encodes frames; action-encoder input matches 5 x 2
  6. figure    rendered | dataset | goal panel saved for a visual check

Usage (Colab):
  python scripts/check_tworoom_env.py --h5 $STABLEWM_HOME/datasets/tworoom/tworoom.h5 \
      --out_dir /content/drive/MyDrive/quest_wm_tworoom/results/env_check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

# Same reset protocol as the LeWM paper's Two-Room eval (third_party/le-wm/config/eval/tworoom.yaml).
CALLABLES = [
    {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
    {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
]
REQUIRED = ["pixels", "action", "ep_len", "ep_offset", "proprio"]
SUCCESS_RADIUS = 16.0  # pixels, TwoRoomEnv.step: terminated = dist < 16

failed: list[str] = []


def report(name: str, ok: bool | None, msg: str = "") -> None:
    tag = "PASS" if ok else ("WARN" if ok is None else "FAIL")
    print(f"[{tag}] {name}: {msg}", flush=True)
    if ok is False:
        failed.append(name)


def check_dataset(path: str, goal_offset: int) -> None:
    print("\n== 1. dataset")
    with h5py.File(path, "r") as f:
        for k in f.keys():
            print(f"  {k:32s} {str(f[k].shape):22s} {f[k].dtype}")
        missing = [k for k in REQUIRED if k not in f]
        report("required keys", not missing, f"missing {missing}" if missing else "all present")
        if "action" in f:
            a = f["action"]
            report("action dim", a.shape[1] == 2, f"{a.shape[1]} per step (expect 2) -> block {5 * a.shape[1]}")
        if "ep_len" in f:
            L = f["ep_len"][:]
            print(f"  episodes {len(L)}  frames {L.sum()}  len min/median/max {L.min()}/{int(np.median(L))}/{L.max()}")
            short = float((L <= goal_offset + 1).mean())
            report("episodes long enough for +goal", short < 0.5,
                   f"{short:.0%} of episodes are too short for a goal {goal_offset} steps ahead (skipped by the eval)")
        if "proprio" in f and "ep_len" in f:
            pos, off = f["proprio"][:, :2], f["ep_offset"][:]
            rng = np.random.default_rng(0)
            ok_eps = np.nonzero(L > goal_offset + 1)[0]
            e = rng.choice(ok_eps, 5000)
            t = off[e] + (rng.random(5000) * (L[e] - goal_offset - 1)).astype(int)
            d = np.linalg.norm(pos[t + goal_offset] - pos[t], axis=1)
            frac = float((d < SUCCESS_RADIUS).mean())
            report("trivial starts", frac < 0.5,
                   f"{frac:.0%} of (start, start+{goal_offset}) pairs already have the agent within "
                   f"{SUCCESS_RADIUS:.0f} px of its goal: a do-nothing policy would score about this much")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="local path to tworoom.h5")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--wm", default="quentinll/lewm-tworooms")
    ap.add_argument("--n_envs", type=int, default=8)
    ap.add_argument("--goal_offset", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_wm", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    check_dataset(args.h5, args.goal_offset)

    import stable_worldmodel as swm
    from stable_worldmodel.world.world import _apply_callables, _extract_init_goal

    print("\n== 2. env")
    n = args.n_envs
    world = swm.World("swm/TwoRoom-v1", num_envs=n, image_shape=(224, 224), max_episode_steps=100)
    world.reset(seed=0)
    print("  action space:", world.envs.single_action_space)
    for k, v in world.infos.items():
        print(f"  info {k:30s} {getattr(v, 'shape', type(v).__name__)}")
    report("env reset", "pixels" in world.infos, "pixels in infos")

    print("\n== 3. replay dataset states")
    dataset = swm.data.load_dataset(args.h5, keys_to_cache=["action", "proprio"])
    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))
    col = "episode_idx" if "episode_idx" in names else "ep_idx"
    ep_col, step_col = dataset.get_col_data(col), dataset.get_col_data("step_idx")
    ep_ids = np.unique(ep_col)
    ep_len = {e: step_col[ep_col == e].max() + 1 for e in ep_ids}
    valid = np.nonzero(step_col <= np.array([ep_len[e] - args.goal_offset - 1 for e in ep_col]))[0]
    rows = np.sort(valid[np.random.default_rng(args.seed).choice(len(valid), n, replace=False)])
    init_rows, goal_rows, _ = _extract_init_goal(dataset, ep_col[rows].tolist(), step_col[rows].tolist(),
                                                 args.goal_offset)
    print("  init keys:", sorted(init_rows[0]))
    print("  goal keys:", sorted(goal_rows[0]))

    envs = [world.envs.envs[i].unwrapped for i in range(n)]
    diffs, renders = [], []
    for i, env in enumerate(envs):
        _apply_callables(env, CALLABLES, {**init_rows[i], **goal_rows[i]})
        img = np.asarray(env.render())
        renders.append(img)
        ref = np.asarray(init_rows[i]["pixels"])
        if img.shape == ref.shape:
            diffs.append(np.abs(img.astype(np.float32) - ref.astype(np.float32)).mean())
        else:
            print(f"  env {i}: render {img.shape} vs dataset {ref.shape}")
    if diffs:
        md = float(np.mean(diffs))
        report("render matches dataset", True if md < 10 else (None if md < 25 else False),
               f"mean |render - dataset| = {md:.1f} / 255 (per env: {np.round(diffs, 1).tolist()})")
    else:
        report("render matches dataset", None, "shapes differ, compare the PNG by eye")

    print("\n== 4. success logic (one zero-action step, then read `terminated`)")
    at_goal, at_start = [], []
    for i, env in enumerate(envs):
        goal = np.asarray(goal_rows[i]["goal_proprio"])[:2]
        env._set_goal_state(goal)
        env._set_state(goal)
        at_goal.append(bool(env.step(np.zeros(2, dtype=np.float32))[2]))
        env._set_state(np.asarray(init_rows[i]["proprio"])[:2])
        at_start.append(bool(env.step(np.zeros(2, dtype=np.float32))[2]))
    report("goal state scores success", all(at_goal), f"{sum(at_goal)}/{n}")
    report("start state scores failure", None if any(at_start) else True,
           f"{sum(at_start)}/{n} starts already successful (agent barely moves in those episodes)")

    if not args.skip_wm:
        print("\n== 5. LeWM")
        from questwm.wm import load_lewm

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_lewm(args.wm, dev)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

        def enc(imgs):
            x = torch.from_numpy(np.stack(imgs)).to(dev).permute(0, 3, 1, 2).float() / 255
            if x.shape[-1] != 224:
                x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", antialias=True)
            with torch.inference_mode():
                return model.encode({"pixels": ((x - mean) / std)[:, None]})["emb"][:, 0]

        z0 = enc([r["pixels"] for r in init_rows])
        zg = enc([r["goal"] for r in goal_rows])
        report("encode", z0.ndim == 2 and torch.isfinite(z0).all().item(), f"emb {tuple(z0.shape)}")
        print("  predictor.num_frames:", getattr(model.predictor, "num_frames", "?"), "(paper: 1 on Two-Room)")
        a_in = next(p for p in model.action_encoder.parameters() if p.ndim >= 2).shape
        print("  action_encoder first weight:", tuple(a_in), "(an input dim of 10 = 5 steps x 2-d)")
        print(f"  mean ||z_start - z_goal|| = {(z0 - zg).norm(dim=1).mean():.2f}, "
              f"mean ||z|| = {z0.norm(dim=1).mean():.2f}")

    print("\n== 6. figure")
    import imageio.v2 as imageio

    from PIL import Image

    def sq(img):  # dataset frames may be stored at another resolution than the 224 x 224 render
        return np.asarray(Image.fromarray(np.asarray(img, dtype=np.uint8)).resize((224, 224)))

    panel = np.concatenate([np.concatenate([sq(renders[i]), sq(init_rows[i]["pixels"]),
                                            sq(goal_rows[i]["goal"])], 1)
                            for i in range(min(n, 4))], 0)
    imageio.imwrite(out / "check_tworoom_env.png", panel)
    print("  saved", out / "check_tworoom_env.png", "(columns: rendered | dataset start | dataset goal)")

    print("\nFAILED:" if failed else "\nALL CHECKS PASSED", failed or "")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
