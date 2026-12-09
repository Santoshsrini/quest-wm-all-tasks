"""Smoke test for the OGBench-Cube setup: data, environment, success logic, pretrained LeWM.

Run on Colab after the Cube dataset is on local disk. Nothing is trained. Every check prints
PASS / WARN / FAIL, and the script exits non-zero if any check FAILs.

  1. dataset   h5 keys, action dim, episode stats, share of "already solved" eval starts
  2. env       swm/OGBCube-v0 builds and resets; action / info spaces
  3. replay    set_state(qpos, qvel) from the dataset reproduces the dataset frame
  4. success   the env scores the dataset goal state as success and (most) starts as failure
  5. lewm      quentinll/lewm-cube loads and encodes frames; action-encoder input matches 5 x 5
  6. figure    rendered | dataset | goal panel saved for a visual check

Usage (Colab):
  python scripts/check_cube_env.py --h5 $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5 \
      --out_dir /content/drive/MyDrive/quest_wm_cube/results/env_check
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

# Same env + reset protocol as the LeWM paper's Cube eval
# (third_party/stable-worldmodel/scripts/plan/config/cube.yaml).
WORLD_KW = dict(env_type="single", ob_type="states", multiview=False, width=224, height=224,
                visualize_info=False, terminate_at_goal=True)
CALLABLES = [
    {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
    {"method": "set_target_pos", "args": {
        "cube_id": {"value": 0, "in_dataset": False},
        "target_pos": {"value": "goal_privileged_block_0_pos"},
        "target_quat": {"value": "goal_privileged_block_0_quat"}}},
]
REQUIRED = ["pixels", "action", "ep_len", "ep_offset", "qpos", "qvel",
            "privileged_block_0_pos", "privileged_block_0_quat"]
SUCCESS_RADIUS = 0.04  # metres, CubeEnv._compute_successes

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
            report("action dim", a.shape[1] == 5, f"{a.shape[1]} per step (expect 5) -> block {5 * a.shape[1]}")
        if "ep_len" in f:
            L = f["ep_len"][:]
            print(f"  episodes {len(L)}  frames {L.sum()}  len min/median/max {L.min()}/{int(np.median(L))}/{L.max()}")
        if "privileged_block_0_pos" in f and "ep_len" in f:
            # how often is the cube already within the success radius of the +goal_offset frame?
            pos, off = f["privileged_block_0_pos"][:], f["ep_offset"][:]
            rng = np.random.default_rng(0)
            ok_eps = np.nonzero(L > goal_offset + 1)[0]
            e = rng.choice(ok_eps, 5000)
            t = off[e] + (rng.random(5000) * (L[e] - goal_offset - 1)).astype(int)
            d = np.linalg.norm(pos[t + goal_offset] - pos[t], axis=1)
            frac = float((d <= SUCCESS_RADIUS).mean())
            report("trivial starts", frac < 0.5,
                   f"{frac:.0%} of (start, start+{goal_offset}) pairs already have the cube within "
                   f"{SUCCESS_RADIUS} m of its goal: a do-nothing policy would score about this much")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="local path to cube_single_expert.h5")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--wm", default="quentinll/lewm-cube")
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
    world = swm.World("swm/OGBCube-v0", num_envs=n, image_shape=(224, 224), max_episode_steps=100, **WORLD_KW)
    world.reset(seed=0)
    print("  action space:", world.envs.single_action_space)
    for k, v in world.infos.items():
        print(f"  info {k:30s} {getattr(v, 'shape', type(v).__name__)}")
    report("env reset", "pixels" in world.infos, "pixels in infos")

    print("\n== 3. replay dataset states")
    dataset = swm.data.load_dataset(args.h5, keys_to_cache=["action"])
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

    print("\n== 4. success logic")
    at_goal, at_start = [], []
    for i, env in enumerate(envs):
        env.set_state(goal_rows[i]["goal_qpos"], goal_rows[i]["goal_qvel"])
        env.post_step()
        at_goal.append(bool(env._success))
        env.set_state(init_rows[i]["qpos"], init_rows[i]["qvel"])
        env.post_step()
        at_start.append(bool(env._success))
    report("goal state scores success", all(at_goal), f"{sum(at_goal)}/{n}")
    report("start state scores failure", None if any(at_start) else True,
           f"{sum(at_start)}/{n} starts already successful (cube barely moves in those episodes)")

    if not args.skip_wm:
        print("\n== 5. LeWM")
        from questwm.wm import load_lewm

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_lewm(args.wm, dev)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

        def enc(imgs):
            x = torch.from_numpy(np.stack(imgs)).to(dev).permute(0, 3, 1, 2).float() / 255
            with torch.inference_mode():
                return model.encode({"pixels": ((x - mean) / std)[:, None]})["emb"][:, 0]

        z0 = enc([r["pixels"] for r in init_rows])
        zg = enc([r["goal"] for r in goal_rows])
        report("encode", z0.ndim == 2 and torch.isfinite(z0).all().item(), f"emb {tuple(z0.shape)}")
        print("  predictor.num_frames:", getattr(model.predictor, "num_frames", "?"))
        a_in = next(p for p in model.action_encoder.parameters() if p.ndim >= 2).shape
        print("  action_encoder first weight:", tuple(a_in), "(an input dim of 25 = 5 steps x 5-d)")
        print(f"  mean ||z_start - z_goal|| = {(z0 - zg).norm(dim=1).mean():.2f}, "
              f"mean ||z|| = {z0.norm(dim=1).mean():.2f}")

    print("\n== 6. figure")
    import imageio.v2 as imageio

    panel = np.concatenate([np.concatenate([renders[i], np.asarray(init_rows[i]["pixels"]),
                                            np.asarray(goal_rows[i]["goal"])], 1)
                            for i in range(min(n, 4))], 0)
    imageio.imwrite(out / "check_cube_env.png", panel)
    print("  saved", out / "check_cube_env.png", "(columns: rendered | dataset start | dataset goal)")

    print("\nFAILED:" if failed else "\nALL CHECKS PASSED", failed or "")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
