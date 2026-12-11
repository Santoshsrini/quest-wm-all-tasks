# VQ-BeT × JEPA: Learned Priors for World-Model Planning

Quest Lab, IISc: a Physical AI research sprint on goal-conditioned control.

**Website:** [santoshsrini.github.io/quest-wm-all-tasks](https://santoshsrini.github.io/quest-wm-all-tasks/): overview, results and every evaluation rollout.

We combine a frozen **JEPA world model** (LeWorldModel, LeWM) with **VQ-BeT**, a goal-conditioned imitation policy.
VQ-BeT proposes action plans, and LeWM scores them in its latent space. We compare three methods on four tasks
from the LeWM paper, under the paper's evaluation protocol.

**Headline:** the combination is the best or tied-best method on every task. It scores 256 plans per decision,
against 3,000 for the paper's CEM planner (9,000 on PushT).

## Methods

| Method | How actions are chosen |
|---|---|
| **Imitation (VQ-BeT)** | The policy predicts the next 5-step action block from the goal and the current frame. No search. |
| **Planning (LeWM + CEM)** | The LeWM paper's planner. It samples 300 Gaussian plans of 25 steps, scores them by the distance between the predicted final embedding and the goal embedding, refits to the best 30, and repeats 10× (30× on PushT). It then executes the mean plan. |
| **Both (ours): VQ-BeT prior + LeWM** | VQ-BeT imagines 64 plans inside LeWM (policy → action block → LeWM predicts the next embedding → policy …), scored with the same cost. Then 3 CEM rounds start from the best 8. It executes the best-scoring plan. |

The two planners execute 25 steps and then replan. VQ-BeT is trained the same way on every task, and the combination
uses the same settings everywhere.

## Protocol (the same for every task and method)

- **Model and data:** the authors' released LeWM checkpoints and datasets (`quentinll/lewm-{pusht,cube,tworooms,reacher}`).
- **Evaluation:** 50 episodes, seed 42. Each episode starts from a dataset state. The goal is the image of the state
  25 steps later, and the budget is 50 steps.
- **Inputs:** the models see images only.
- **Success:** each environment's own success check, as in the paper.

| Task | Success means |
|---|---|
| PushT | the T-block and the agent are close to their goal poses |
| OGBench-Cube | the cube is within 4 cm of its goal position |
| Two-Room | the agent is within 16 px of the goal |
| DMC Reacher | every joint is within 0.05 rad of the goal pose |

**Trivial episodes:** a *trivial* episode starts already within the success radius. "Non-trivial" counts the others
(not computed for PushT).

## Results

**Success rate (%)**, with non-trivial episodes solved in brackets:

| Method | PushT | OGBench-Cube | Two-Room | DMC Reacher |
|---|---|---|---|---|
| Imitation (VQ-BeT) | 36 | 68 (18/33) | **100** (47/47) | 84 (42/50) |
| Planning (LeWM + CEM) | 90 | 76 (21/33) | 86 (40/47) | 76 (38/50) |
| **Both (ours)** | **92** | **100** (33/33) | **100** (47/47) | **86** (43/50) |

**Plans scored per decision**, a GPU-independent measure of planning cost:

| Method | PushT | OGBench-Cube | Two-Room | DMC Reacher |
|---|---|---|---|---|
| Imitation (VQ-BeT) | 0 | 0 | 0 | 0 |
| Planning (LeWM + CEM) | 9,000 | 3,000 | 3,000 | 3,000 |
| **Both (ours)** | **256** | **256** | **256** | **256** |

Imitation makes one policy forward pass per decision. Wall-clock times on the same GPU: PushT 31.0 s (CEM) vs 1.36 s (ours),
about 23× faster; Reacher 24.9 s vs 3.3 s, about 7.5× faster.

### What happened, task by task
- **PushT:** imitation alone is weak (36%), because precise pushing needs search. Ours matches CEM (92% vs 90%) about 23× faster.
- **Cube:** ours solves all 50 episodes, including all 33 non-trivial ones. Our CEM (76%) agrees with the paper's 74%.
- **Two-Room:** the demonstrations show an easy route through the door, so both VQ-BeT methods reach 100% and CEM misses 7.
- **Reacher:** imitation beats CEM (84% vs 76%). Ours is best (86%) and about 7.5× faster than CEM.

### Caveats
- **Statistical precision:** one seed and 50 episodes per task, so each number is roughly ±6 points.
- **Success rules:** they follow the paper. On Cube only the cube's position counts, not the arm or the gripper.
- **Episode sample:** the paper's sampler draws from `len(valid) - 1` start rows and ours from `len(valid)`, so our
  50 episodes are a slightly different sample from the same distribution. All methods share the same 50 episodes.

## Architecture

- **LeWM (frozen, pretrained by the authors):**
  - ViT-tiny encoder → 192-d embedding;
  - transformer predictor with action conditioning over a 3-frame history;
  - actions grouped into 5-step blocks (frameskip 5).
- **VQ-BeT (trained by us, on pre-computed LeWM embeddings):**
  - **Stage 1, action tokenizer:** residual VQ with 2 codebooks × 16 codes and a 64-d latent.
  - **Stage 2, policy:** a transformer over `[z_goal, z_t-10, z_t-5, z_t]`. It predicts the codes of one 5-step block plus a continuous offset.
  - **Goals:** hindsight goals 1–60 steps ahead.
  - **Training:** 6k tokenizer steps and 40k policy steps.

## Setup

```
Mac (code + CPU tests) ──git push──► private GitHub repo ──git pull──► Colab (GPU) ──► Google Drive (data, checkpoints, results)
                                                                                    └─► Weights & Biases (curves, videos)
```

- **Notebooks:** each task has one self-contained Colab notebook: `notebooks/colab_{pusht,cube,tworoom,reacher}.ipynb`.
  Each covers setup, data, environment check, CEM eval, embeddings, VQ-BeT training, VQ-BeT evals and results.
- **Resuming:** every step skips work whose outputs already exist, and training resumes from `last.pt`, so after a
  disconnect you just re-run the cells.
- **Secrets:** `GH_TOKEN` and `WANDB_API_KEY` live in Colab Secrets.
- **Dependencies:** pinned in `colab_requirements.txt` (stable-worldmodel at a fixed commit, `transformers<5`).
- **Local tests:** `python -m pytest tests -q`.

**For readers:** `notebooks/summary.ipynb` tells the whole story (methods, protocol, results and interpretation).
`notebooks/rollouts.html` holds every evaluation video (4 tasks × 3 methods × 50 episodes) in one file that opens
offline in any browser.

## Repository layout

```
src/questwm/vqbet.py       residual-VQ tokenizer, goal-conditioned VQ-BeT policy, imagine() inside LeWM
src/questwm/solver.py      VQBeTPriorSolver (imitation / prior + refinement), plugs into stable-worldmodel
src/questwm/data.py        GPU sampler over pre-computed embeddings (hindsight goals)
src/questwm/wm.py          load the pretrained LeWM
scripts/embed_dataset.py   pixels → per-frame LeWM embeddings
scripts/train_vqbet.py     tokenizer + policy training, auto-resume, W&B
scripts/eval_pusht.py      PushT evaluation (CEM / VQ-BeT / prior)
scripts/eval_cube.py       Cube evaluation
scripts/eval_task.py       Two-Room and Reacher evaluation (task table)
scripts/check_*_env.py     per-task environment and data checks
notebooks/                 Colab runners, summary.ipynb, rollouts.html
tests/test_vqbet.py        CPU tests
```

## References
- LeWorldModel: [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm); checkpoints and data on Hugging Face (`quentinll/lewm-*`).
- stable-worldmodel: [galilai-group/stable-worldmodel](https://github.com/galilai-group/stable-worldmodel).
- VQ-BeT: Lee et al., *Behavior Generation with Latent Actions*, ICML 2024.
