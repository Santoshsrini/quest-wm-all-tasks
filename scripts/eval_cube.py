"""Goal-conditioned OGBench-Cube evaluation (LeWM protocol).

Protocol (identical to stable-worldmodel scripts/plan/config/cube.yaml / LeWM paper):
50 start states sampled from the dataset (seed 42), goal = state 25 env steps later in the same
episode (cube target set to the goal cube pose), 50-step budget, frameskip / action block 5.
Success: the cube is within 4 cm of its goal position.

Methods:
  --method random    sanity floor (environment + protocol check, no model)
  (cem, vqbet and prior come next, once the environment is verified)

Example:
  python scripts/eval_cube.py --method random --dataset $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5 \
      --out_dir $DRIVE/results
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import time
from pathlib import Path

import numpy as np

import stable_worldmodel as swm

WORLD_KW = dict(env_type="single", ob_type="states", multiview=False, width=224, height=224,
                visualize_info=False, terminate_at_goal=True)
CALLABLES = [
    {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
    {"method": "set_target_pos", "args": {
        "cube_id": {"value": 0, "in_dataset": False},
        "target_pos": {"value": "goal_privileged_block_0_pos"},
        "target_quat": {"value": "goal_privileged_block_0_quat"}}},
]


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="random", choices=["random"])
    ap.add_argument("--tag", default=None, help="results/W&B name (default: the method)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dataset", required=True, help="local path to cube_single_expert.h5")
    ap.add_argument("--num_eval", type=int, default=50)
    ap.add_argument("--goal_offset", type=int, default=25)
    ap.add_argument("--eval_budget", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--n_videos", type=int, default=4, help="successful rollouts to upload (plus half as many failures)")
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--wandb_project", default="quest-wm-cube")
    return ap.parse_args()


def main():
    args = get_args()
    args.tag = args.tag or args.method
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    world = swm.World("swm/OGBCube-v0", num_envs=args.num_eval, image_shape=(224, 224),
                      max_episode_steps=2 * args.eval_budget, **WORLD_KW)
    dataset = swm.data.load_dataset(args.dataset, keys_to_cache=["action"])
    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))
    col = "episode_idx" if "episode_idx" in names else "ep_idx"

    policy = swm.policy.RandomPolicy()

    # ---- sample start states exactly like eval_wm.py ----
    ep_ids = np.unique(dataset.get_col_data(col))
    ep_col, step_col = dataset.get_col_data(col), dataset.get_col_data("step_idx")
    ep_len = np.array([step_col[ep_col == e].max() + 1 for e in ep_ids])
    max_start = dict(zip(ep_ids, ep_len - args.goal_offset - 1))
    valid = np.nonzero(step_col <= np.array([max_start[e] for e in ep_col]))[0]
    rng = np.random.default_rng(args.seed)
    rows = np.sort(valid[rng.choice(len(valid), size=args.num_eval, replace=False)])
    eval_eps, eval_start = ep_col[rows], step_col[rows]

    world.set_policy(policy)
    t0 = time.time()
    metrics = world.evaluate(
        dataset=dataset, start_steps=eval_start.tolist(), goal_offset=args.goal_offset,
        eval_budget=args.eval_budget, episodes_idx=eval_eps.tolist(), callables=CALLABLES,
        video=None if args.no_video else out_dir,
    )
    wall = time.time() - t0

    result = {
        "tag": args.tag,
        "task": "ogbench_cube_single",
        "args": vars(args),
        "metrics": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in metrics.items()},
        "eval_wall_s": wall,
        "solve_time_mean_s": None,
        "n_solves": 0,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "args"}, indent=2, default=str))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))

    if not args.no_wandb:
        import wandb

        run = wandb.init(project=args.wandb_project, name=f"eval/{args.tag}", job_type="eval", config=vars(args))
        flat = {f"eval/{k}": v for k, v in result["metrics"].items() if np.isscalar(v)}
        flat["eval/wall_s"] = wall
        run.log(flat)
        succ = list(result["metrics"].get("episode_successes", []))
        run.log({"eval/episodes": wandb.Table(columns=["env", "success"],
                                              data=[[i, bool(s)] for i, s in enumerate(succ)])})
        ok = [i for i, s in enumerate(succ) if s][:args.n_videos]
        bad = [i for i, s in enumerate(succ) if not s][:max(1, args.n_videos // 2)]
        for kind, ids in (("success", ok), ("failure", bad)):
            for i in ids:
                mp4 = out_dir / f"env_{i}.mp4"
                if mp4.exists():
                    run.log({f"video/{kind}_env{i}": wandb.Video(str(mp4), format="mp4",
                                                                 caption=f"{args.tag} env {i}: {kind}")})
        run.finish()


if __name__ == "__main__":
    main()
