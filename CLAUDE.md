# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Quest Lab (IISc) research sprint: VQ-BeT × JEPA (LeWorldModel) on four goal-conditioned tasks from the LeWM paper
(PushT, OGBench-Cube, Two-Room, DMC Reacher). VQ-BeT is used as a learned proposal prior for planning in a frozen
LeWM latent space. All four tasks are done.

## How results are presented
- Exactly three methods everywhere: **Imitation (VQ-BeT)**, **Planning (LeWM + CEM)**, **Both (ours): VQ-BeT prior + LeWM**.
  Internal PushT labels map as M1 = imitation (`m1_policy_greedy`), M0 = CEM (`m0_cem300x30`), M2+ = ours
  (`m2p_prior64_ref3`); other tasks use tags `vqbet_policy`, `cem_300x10`, `prior64_ref3`. Do not reintroduce
  B1/M2/sweeps/extra seeds/significance tests in user-facing text unless asked.
- Final results (seed 42, 50 eps; success %): PushT 36 / 90 / 92; Cube 68 / 76 / 100; Two-Room 100 / 86 / 100;
  Reacher 84 / 76 / 86 (imitation / CEM / ours). Cost is reported as plans scored per decision (0 / 3,000 or
  9,000 on PushT / 256), not wall-clock, because tasks ran on different GPUs.
- README.md: one success table and one cost table (methods × tasks), short per-task notes, caveats.
  notebooks/summary.ipynb is the reader-facing story (edited by the user; keep their edits).
  notebooks/rollouts.html embeds all 600 eval videos (built in Colab from the Drive results folders).
- Our eval samples episodes with `rng.choice(len(valid))`; le-wm's eval.py uses `len(valid_indices) - 1`, so our 50
  episodes differ from the paper's (same rules and distribution). Do not claim identical episodes.
- Do not change eval/training code unless the user asks; results are final.

## Environment constraints
- The Mac (M1, 8 GB) has under 1 GB of free disk. Do NOT pip install heavy packages locally.
  Run local tests with the existing conda env plus scratchpad NumPy<2:
  `PYTHONPATH=<scratchpad>/pylib:src ~/miniconda3/envs/vq-bet/bin/python -m pytest tests -q`
  Single test: append `tests/test_vqbet.py::test_imagine_matches_rollout_indexing`.
  That env has torch 1.12, so code in src/ must avoid torch>=2-only APIs such as
  F.scaled_dot_product_attention. stable-worldmodel is NOT installed locally, and the tests
  stub LeWM and the cost evaluator (`StubWM` and `StubCost` in tests/test_vqbet.py).
  Only scripts/ may import `stable_worldmodel` at top level. src/ imports it lazily (see wm.py).
- All GPU work runs on Colab Pro through notebooks/colab_{pusht,cube,tworoom,reacher}.ipynb. Code reaches
  Colab through a private GitHub repo (`git pull`, then `pip install -e`, so pushing to master
  is how code gets deployed). Persistent state lives in Drive under
  MyDrive/quest_wm/{data,embeddings,checkpoints,results}.
- third_party/ (gitignored) holds read-only clones of le-wm, stable-worldmodel and dino_wm.
  Use them to check upstream APIs (e.g. `LeWM.rollout`, `CEMSolver`, `WorldModelPolicy`).
- Large artifacts (*.pt, *.npy, *.h5, *.mp4, *.pdf) are gitignored. The loose mp4s and PDFs in
  the repo root are local reference material only.

## Conventions
- Pin stable-worldmodel to the GitHub commit in colab_requirements.txt (PyPI 0.1.1 is OLDER
  and lacks swm.planning). Its CEMSolver takes `cost=` (ShootingCostEvaluator), not `model=`.
  le-wm's own eval.py targets an older API: use our scripts/eval_pusht.py.
  Keep `transformers<5`: the LeWM checkpoint uses 4.x ViT key names (wm.py remaps them as a fallback).
- Actions are z-scored per 2D step, then flattened into 10-d blocks (frameskip 5),
  matching swm's training and evaluation.
- Every long-running script must be resumable and skip work whose outputs already exist.
  The notebook gates each step on an output file (`meta.json`, `vqbet.pt`, `<tag>/result.json`),
  and train_vqbet.py resumes from `<out_dir>/last.pt`.
- Eval run tags name result folders and W&B runs. Seed variants use the suffix `_s43`/`_s44`
  (no suffix means seed 42). The notebook's analysis cell parses that suffix.

## Second task: OGBench-Cube
- Only three methods on Cube (`vqbet`, `cem`, `prior`). Leave the PushT code paths and their notebook unchanged.
- Cube lives in scripts/check_cube_env.py, scripts/eval_cube.py and notebooks/colab_cube.ipynb.
  Drive root: MyDrive/quest_wm_cube. W&B project: `quest-wm-cube`.
- The env/reset protocol is copied from third_party/stable-worldmodel/scripts/plan/config/cube.yaml.
  The dataset column `privileged_block_0_pos` becomes `goal_privileged_block_0_pos` in the goal row
  (swm `_extract_init_goal`). CubeEnv only recomputes success in `post_step()`.
- `eval_cube.py --method cem` defaults to 10 CEM iterations (paper App. D: 10 on Cube, 30 on PushT). Every result.json
  holds `episode_trivial` and `success_rate_nontrivial` (the cube already starts within 4 cm of its goal in about 37% of episodes).
- Cube actions are 5-d, so a block is 25-d. train_vqbet.py takes the per-step action dim from action.npy
  (`action_dim = A * frameskip`). Cube embeddings: `embed_dataset.py --wm quentinll/lewm-cube` (default is
  lewm-pusht); meta.json records `wm` and `action_dim`. Drive: quest_wm_cube/embeddings/lewm_cube.

## Third task: Two-Room (done, same three methods as Cube)
- scripts/check_tworoom_env.py, notebooks/colab_tworoom.ipynb. Drive: MyDrive/quest_wm_tworoom. W&B: `quest-wm-tworoom`.
- scripts/eval_task.py is eval_cube.py generalised with a `TASKS` table (`--task {cube,tworoom}`). eval_cube.py
  stays as the reference script for the Cube results.
- Protocol from third_party/le-wm/config/eval/tworoom.yaml: callables `_set_state(proprio)` / `_set_goal_state(goal_proprio)`,
  success = agent within 16 px of the target (`terminated` in TwoRoomEnv.step). Actions are 2-d (block 10-d).
  The released `quentinll/lewm-tworooms` checkpoint has a 3-frame predictor history (paper text says 1); CEM 300 x 10.

## Fourth task: DMC Reacher (done, same three methods)
- scripts/check_reacher_env.py, notebooks/colab_reacher.ipynb. Drive: MyDrive/quest_wm_reacher. W&B: `quest-wm-reacher`.
  `eval_task.py --task reacher`.
- Protocol from third_party/le-wm/config/eval/reacher.yaml: `swm/ReacherDMControl-v0` with `task=qpos_match`,
  callables `set_state(qpos, qvel)` / `set_target_qpos(goal_qpos)`; success = every joint within 0.05 rad of the goal
  pose (ReacherQPosMatchTask). Actions 2-d (block 10-d). Needs dm_control (no ogbench).
- Dataset provenance is unclear: the paper text says SAC, while the file is named `reacher_random` and our check found
  uncorrelated actions (corr 0.00, std 0.577). Do not state either as fact in user-facing text.

## Pipeline (scripts/, each invoked from the notebook)
1. `embed_dataset.py --h5 ... --encoder {lewm,resnet18,dinov2} --out_dir E/<enc>`: encodes every
   frame once with a frozen encoder. Writes emb.npy (fp16), action.npy (z-scored per step),
   ep_len/ep_offset.npy and meta.json (action mean/std).
2. `train_vqbet.py --emb_dir E/<enc> --out_dir C/vqbet_<enc>`: stage 1 (residual-VQ action
   tokenizer), then stage 2 (goal-conditioned transformer). Never touches pixels. Final output is
   `vqbet.pt`, a self-describing checkpoint `{cfg, state_dict}` (src/questwm/io.py).
3. `eval_pusht.py --solver {cem,vqbet,random} --tag T --out_dir R`: the LeWM-paper protocol
   (50 eps, seed 42, goal = +25 steps, 50-step budget). Writes `R/T/result.json`
   (`metrics.episode_successes` and `solve_time_mean_s`) plus env_<i>.mp4, and logs to W&B
   project `quest-wm`. Method flags are listed in the module docstring and the notebook's `runs` dict.
4. `log_rollouts.py`: uploads videos from a finished eval to W&B afterwards.

## Architecture (src/questwm)
- `vqbet.py`: `ResidualVQ` (EMA codebooks, initialised from the first batch, dead-code reset),
  `ActionVQVAE`, and `VQBeTPolicy`. The policy reads tokens `[z_goal, z_hist...]`, predicts codes
  hierarchically (head l sees the one-hots of codes < l), then predicts an offset.
  `policy.train()` forces the tokenizer back to eval mode so the codebooks stay frozen in stage 2.
  `imagine()` runs the policy inside LeWM: sample a block, then `wm.predict` the next latent,
  then repeat. Its indexing must mirror `LeWM.rollout` (a test checks this).
- `solver.py`: `VQBeTPriorSolver` implements stable-worldmodel's `Solver` protocol
  (`configure`/`solve`/`action_dim`/`horizon`/`n_envs`), so `swm.policy.WorldModelPolicy` can
  use it in place of `CEMSolver`. It scores candidates with the same
  `ShootingCostEvaluator(LeWM, GoalMSE)` as M0, which keeps methods comparable. Modes:
  num_samples=1 + greedy (M1), N samples (M2), + n_refine CEM rounds seeded from the top-k (M2+),
  and `feat_encoder` set (B1: policy on ResNet features, no scoring).
  `TimedSolver` defines the protocol members explicitly. Don't switch it to `__getattr__`,
  because Python ≥3.12 Protocol isinstance checks would break.
- `data.py`: `EmbeddingSampler` keeps all embeddings on the GPU. It does hindsight goal
  relabelling (1–60 steps ahead, clipped to the episode end), clamps history to the episode start
  (matching `pad_history`), and uses a fixed train/val episode split (rng 1234, independent of seed).
- `encoders.py`: `build_encoder(name)` is shared by offline embedding and online eval, so
  training and inference features match exactly. Inputs are ImageNet-normalised 224×224 images.
- `wm.py`: `load_lewm()` returns the frozen pretrained LeWM, with a ViT key remap fallback.
