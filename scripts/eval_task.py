"""Goal-conditioned evaluation (LeWM protocol) for OGBench-Cube, Two-Room and DMC Reacher.

Same protocol for every task (LeWM paper App. D, F.1): 50 start states sampled from the dataset (seed 42),
goal = the state 25 env steps later in the same episode, 50-step budget, frameskip / action block 5.
Per task (TASKS below): env, reset callables, success radius, LeWM checkpoint.
  cube     swm/OGBCube-v0, quentinll/lewm-cube, success = cube within 4 cm of its goal
  tworoom  swm/TwoRoom-v1, quentinll/lewm-tworooms, success = agent within 16 px of the goal
  reacher  swm/ReacherDMControl-v0 (task qpos_match), quentinll/lewm-reacher,
           success = every joint within 0.05 rad of the goal pose

Methods (same as scripts/eval_cube.py, which stays the reference for the Cube results):
  --method random    sanity floor (no model)
  --method cem       LeWM + CEM, the paper's planner: 300 samples x 10 iterations (all three tasks),
                     top-30 elites, initial variance 1, horizon 5 blocks, execute all 5 then replan.
  --method vqbet     VQ-BeT policy alone: one greedy 5-step block, executed, then query again.
  --method prior     VQ-BeT prior + LeWM planning: 64 VQ-BeT samples in LeWM imagination + 3 CEM rounds
                     (64 samples) from the best 8; same cost, horizon and replanning as cem.

Every run also reports success on the *non-trivial* episodes (the agent/cube does not already start
within the success radius of its goal).

Example:
  python scripts/eval_task.py --task tworoom --method random \
      --dataset $STABLEWM_HOME/datasets/tworoom/tworoom.h5 --out_dir $DRIVE/results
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

TASKS = {
    # third_party/stable-worldmodel/scripts/plan/config/cube.yaml
    "cube": dict(
        env="swm/OGBCube-v0", wm="quentinll/lewm-cube",
        world_kw=dict(env_type="single", ob_type="states", multiview=False, width=224, height=224,
                      visualize_info=False, terminate_at_goal=True),
        callables=[
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {"method": "set_target_pos", "args": {
                "cube_id": {"value": 0, "in_dataset": False},
                "target_pos": {"value": "goal_privileged_block_0_pos"},
                "target_quat": {"value": "goal_privileged_block_0_quat"}}},
        ],
        pos_key="privileged_block_0_pos", radius=0.04,  # metres, CubeEnv._compute_successes
        dist="l2", scale_keys=["action"]),
    # third_party/le-wm/config/eval/tworoom.yaml
    "tworoom": dict(
        env="swm/TwoRoom-v1", wm="quentinll/lewm-tworooms", world_kw={},
        callables=[
            {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
        ],
        pos_key="proprio", pos_dims=2, radius=16.0,  # pixels, TwoRoomEnv.step: terminated = dist < 16
        dist="l2", scale_keys=["action", "proprio"]),
    # third_party/le-wm/config/eval/reacher.yaml
    "reacher": dict(
        env="swm/ReacherDMControl-v0", wm="quentinll/lewm-reacher", world_kw=dict(task="qpos_match"),
        callables=[
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {"method": "set_target_qpos", "args": {"target_qpos": {"value": "goal_qpos"}}},
        ],
        pos_key="qpos", radius=0.05,  # radians per joint, ReacherQPosMatchTask: all |qpos - target| < 0.05
        dist="max_abs", scale_keys=["action"]),
}


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--method", default="random", choices=["random", "cem", "vqbet", "prior"])
    ap.add_argument("--tag", default=None, help="results/W&B name (default: random / cem_300x<steps> / vqbet_policy / prior<N>_ref<k>)")
    ap.add_argument("--vqbet_ckpt", default=None, help="vqbet.pt (methods vqbet and prior)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dataset", required=True, help="local path to the task's .h5")
    ap.add_argument("--wm", default=None, help="load_pretrained name (default: the task's LeWM)")
    ap.add_argument("--num_eval", type=int, default=50)
    ap.add_argument("--goal_offset", type=int, default=25)
    ap.add_argument("--eval_budget", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    # planning (LeWM paper App. D)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--receding_horizon", type=int, default=5)
    ap.add_argument("--history_len", type=int, default=1)
    ap.add_argument("--action_block", type=int, default=5)
    ap.add_argument("--cem_samples", type=int, default=300)
    ap.add_argument("--cem_steps", type=int, default=10)
    ap.add_argument("--cem_topk", type=int, default=30)
    # VQ-BeT prior (--method prior), PushT M2+ settings
    ap.add_argument("--num_samples", type=int, default=64)
    ap.add_argument("--n_refine", type=int, default=3)
    ap.add_argument("--refine_samples", type=int, default=64)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--n_videos", type=int, default=4, help="successful rollouts to upload (plus half as many failures)")
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--wandb_project", default=None, help="default: quest-wm-<task>")
    args = ap.parse_args()
    args.wm = args.wm or TASKS[args.task]["wm"]
    args.wandb_project = args.wandb_project or f"quest-wm-{args.task}"
    return args


def img_transform(size: int = 224):
    import stable_pretraining as spt
    import torch
    from torchvision.transforms import v2 as transforms

    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=size),
    ])


def build_policy(args, dataset):
    """Returns (policy, TimedSolver or None)."""
    if args.method == "random":
        return swm.policy.RandomPolicy(), None

    import torch  # noqa: F401
    from sklearn import preprocessing

    from questwm.solver import TimedSolver
    from questwm.wm import load_lewm

    process = {}
    for k in TASKS[args.task]["scale_keys"]:
        data = dataset.get_col_data(k)
        data = data[~np.isnan(data).any(axis=1)]
        process[k] = preprocessing.StandardScaler().fit(data)
        if k != "action":
            process[f"goal_{k}"] = process[k]
    act = dataset.get_col_data("action")
    transform = {"pixels": img_transform(), "goal": img_transform()}

    model = load_lewm(args.wm, "cuda")
    model.interpolate_pos_encoding = True
    cost = swm.planning.ShootingCostEvaluator(model, swm.planning.GoalMSE())
    if args.method == "cem":
        solver = swm.planning.solver.CEMSolver(
            cost=cost, batch_size=args.num_eval, num_samples=args.cem_samples, var_scale=1.0,
            n_steps=args.cem_steps, topk=args.cem_topk, device="cuda", seed=args.seed)
    else:
        from questwm.io import load_vqbet
        from questwm.solver import VQBeTPriorSolver

        assert args.vqbet_ckpt, "--vqbet_ckpt is required for methods vqbet and prior"
        vqbet, ckpt = load_vqbet(args.vqbet_ckpt, "cuda")
        want = act.shape[1] * args.action_block
        assert ckpt["cfg"]["action_dim"] == want, \
            f"checkpoint action_dim {ckpt['cfg']['action_dim']} != {want} (action dim per step x block)"
        policy_only = args.method == "vqbet"
        solver = VQBeTPriorSolver(
            cost=cost, policy=vqbet, num_samples=1 if policy_only else args.num_samples,
            temperature=args.temperature, greedy=policy_only, n_refine=0 if policy_only else args.n_refine,
            refine_samples=args.refine_samples, topk=args.topk,
            wm_history=getattr(model.predictor, "num_frames", 3), device="cuda", seed=args.seed)
        if policy_only:  # one block, executed, then query the policy again
            args.horizon = args.receding_horizon = 1
    timed = TimedSolver(solver)
    cfg = swm.PlanConfig(horizon=args.horizon, receding_horizon=args.receding_horizon,
                         history_len=args.history_len, action_block=args.action_block)
    policy = swm.policy.WorldModelPolicy(solver=timed, config=cfg, process=process, transform=transform)
    return policy, timed


def main():
    args = get_args()
    default_tag = {"cem": f"cem_{args.cem_samples}x{args.cem_steps}", "vqbet": "vqbet_policy",
                   "prior": f"prior{args.num_samples}_ref{args.n_refine}"}
    args.tag = args.tag or default_tag.get(args.method, args.method)
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    task = TASKS[args.task]
    world = swm.World(task["env"], num_envs=args.num_eval, image_shape=(224, 224),
                      max_episode_steps=2 * args.eval_budget, **task["world_kw"])
    dataset = swm.data.load_dataset(args.dataset, keys_to_cache=sorted({"action", task["pos_key"], *task["scale_keys"]}))
    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))
    col = "episode_idx" if "episode_idx" in names else "ep_idx"

    policy, timed = build_policy(args, dataset)

    # ---- sample start states exactly like eval_wm.py ----
    ep_ids = np.unique(dataset.get_col_data(col))
    ep_col, step_col = dataset.get_col_data(col), dataset.get_col_data("step_idx")
    ep_len = np.array([step_col[ep_col == e].max() + 1 for e in ep_ids])
    max_start = dict(zip(ep_ids, ep_len - args.goal_offset - 1))
    valid = np.nonzero(step_col <= np.array([max_start[e] for e in ep_col]))[0]
    rng = np.random.default_rng(args.seed)
    rows = np.sort(valid[rng.choice(len(valid), size=args.num_eval, replace=False)])
    eval_eps, eval_start = ep_col[rows], step_col[rows]

    # ---- trivial episodes: the agent / cube / arm already starts within the success radius of its goal ----
    goal_rows = rows + args.goal_offset
    assert (ep_col[goal_rows] == eval_eps).all() and (step_col[goal_rows] == eval_start + args.goal_offset).all(), \
        "dataset rows are not contiguous per episode: cannot locate the goal rows"
    pos = dataset.get_col_data(task["pos_key"])[:, :task.get("pos_dims")]  # Two-Room proprio[:2] = agent (x, y)
    diff = pos[goal_rows] - pos[rows]
    d = np.abs(diff).max(axis=1) if task["dist"] == "max_abs" else np.linalg.norm(diff, axis=1)
    trivial = d < task["radius"] if task["dist"] == "max_abs" else d <= task["radius"]

    world.set_policy(policy)
    t0 = time.time()
    metrics = world.evaluate(
        dataset=dataset, start_steps=eval_start.tolist(), goal_offset=args.goal_offset,
        eval_budget=args.eval_budget, episodes_idx=eval_eps.tolist(), callables=task["callables"],
        video=None if args.no_video else out_dir,
    )
    wall = time.time() - t0

    succ = np.asarray(metrics["episode_successes"], dtype=bool)
    nontriv = ~trivial
    result = {
        "tag": args.tag,
        "task": args.task,
        "args": vars(args),
        "metrics": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in metrics.items()},
        "episode_trivial": trivial.tolist(),
        "n_nontrivial": int(nontriv.sum()),
        "success_rate_nontrivial": float(succ[nontriv].mean() * 100) if nontriv.any() else None,
        "eval_wall_s": wall,
        "solve_time_mean_s": float(np.mean(timed.times)) if timed and timed.times else None,
        "n_solves": len(timed.times) if timed else 0,
    }
    print(json.dumps({k: v for k, v in result.items() if k not in ("args", "episode_trivial")}, indent=2, default=str))
    nt = result["success_rate_nontrivial"]
    print(f"\n{args.tag}: success {metrics['success_rate']:.0f}% overall | "
          f"{'n/a' if nt is None else f'{nt:.0f}%'} on the {result['n_nontrivial']} non-trivial episodes"
          + (f" | {result['solve_time_mean_s']:.2f} s per replan" if result["solve_time_mean_s"] else ""))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))

    if not args.no_wandb:
        import wandb

        run = wandb.init(project=args.wandb_project, name=f"eval/{args.tag}", job_type="eval", config=vars(args))
        flat = {f"eval/{k}": v for k, v in result["metrics"].items() if np.isscalar(v)}
        flat.update({"eval/success_rate_nontrivial": result["success_rate_nontrivial"],
                     "eval/n_nontrivial": result["n_nontrivial"], "eval/wall_s": wall})
        if result["solve_time_mean_s"] is not None:
            flat["eval/solve_time_mean_s"] = result["solve_time_mean_s"]
        run.log(flat)
        run.log({"eval/episodes": wandb.Table(columns=["env", "success", "trivial"],
                                              data=[[i, bool(s), bool(t)] for i, (s, t) in enumerate(zip(succ, trivial))])})
        ok = [i for i in range(len(succ)) if succ[i] and not trivial[i]][:args.n_videos]
        bad = [i for i in range(len(succ)) if not succ[i]][:max(1, args.n_videos // 2)]
        for kind, ids in (("success", ok), ("failure", bad)):
            for i in ids:
                mp4 = out_dir / f"env_{i}.mp4"
                if mp4.exists():
                    run.log({f"video/{kind}_env{i}": wandb.Video(str(mp4), format="mp4",
                                                                 caption=f"{args.tag} env {i}: {kind}")})
        run.finish()


if __name__ == "__main__":
    main()
