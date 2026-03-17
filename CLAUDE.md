# Rocket League Evolutionary Computing

## Shell / Environment Rules
- **Always install packages with:** `pip install -q --prefer-binary`
- Never build from source unless explicitly required.
- Reason: Claude Code buffers all bash output in memory; verbose builds (numpy, scipy, etc.) cause the Node.js process to grow to 15GB+ and crash. `-q` minimises output, `--prefer-binary` avoids source builds.

## Project Overview
Evolutionary computing project using RLGym v2 + RocketSim to evolve neural network controllers for Rocket League bots. Starting with a small population (10) on simple tasks, scaling up over time.

## Architecture
```
rl-evo/
├── CLAUDE.md              # This file - project brain
├── TASKS.md               # Task tracker with checkboxes
├── src/
│   ├── __init__.py
│   ├── environment.py     # RLGym environment wrapper
│   ├── genome.py          # Neural network genome (weights as floats)
│   ├── network.py         # Feedforward NN: obs → actions
│   ├── fitness.py         # Layered fitness function
│   ├── evolution.py       # DEAP evolutionary loop
│   ├── neat_evolution.py  # NEAT-style topology-evolving loop
│   ├── logger.py          # Structured JSON experiment logging + compare utility
│   └── config.py          # All hyperparameters in one place
├── viz/
│   ├── trajectory.py      # 2D top-down trajectory plotting
│   └── dashboard.py       # Fitness over generations plot
├── experiments/
│   └── runs/              # Saved experiment results (JSON/pickle)
├── tests/
│   └── ...
└── requirements.txt
```

## Tech Stack
- **Sim**: RLGym v2 with RocketSim (`pip install rlgym[rl-sim]`)
- **Viz**: RLViser for 3D replay (`pip install rlgym[rl-rlviser]`)
- **Evolution**: DEAP
- **NN**: NumPy only (no torch needed for small nets)
- **Plotting**: matplotlib
- **Python**: 3.10+ with pip (no conda for torch-adjacent stuff)

## Key Design Decisions
- Genome = DEAP Individual (list subclass) of floats; convert to numpy via `individual_to_genome()` before passing to network
- Genome size = 936 weights: (20×32 + 32) + (32×8 + 8)
- Network: 20 inputs → 32 hidden (ReLU) → 8 outputs (tanh)
  - Observation layout [0:3] car pos, [3:6] car lin vel, [6:9] car ang vel, [9:12] car euler angles, [12:15] ball pos, [15:18] ball lin vel, [18:20] relative ball x,y (all normalised)
  - Outputs: throttle, steer, pitch, yaw, roll, jump, boost, handbrake
- Action repeat = 8 (standard for RLGym); `np.tile(action, (TICK_SKIP, 1))` → shape `(8, 8)` engine action array
- Jump/boost/handbrake (indices 5-7) are thresholded at 0 from tanh network output
- StateMutator chain: `FixedTeamSizeMutator(blue_size=1, orange_size=0)` → scenario mutator (must add cars before setting positions)
- Scenario mutators: `FixedScenarioMutator` (fixed mid-field), `RandomizedScenarioMutator` (random spawn ranges), `KickoffScenarioMutator` (5 standard RL kickoff positions, yaw faces ball at centre); selected via `GoalScoringEnv(scenario="fixed"|"random"|"kickoff")` or `make_env(scenario=...)`; legacy `randomize` bool still works
- Agent ID obtained dynamically via `next(iter(obs_dict))` (string `'blue-0'` in practice)
- `_NoReward` dummy returns 0 every step; fitness computed externally by fitness.py
- `GoalCondition` = termination (goal scored); `StepLimitCondition(MAX_STEPS=500)` = truncation
- `EPISODE_TIMEOUT` defined in config.py but currently unused; `StepLimitCondition` handles episode length
- GoalScoringEnv wraps RLGym + exposes run_episode(network) → dict of episode stats
- Episode stats (proximity_sum, ball_vel_goal_sum, ball_touches, goal_scored) fed to fitness.py
- Fitness is a weighted sum: W_PROXIMITY=1.0, W_TOUCH=5.0, W_BALL_VEL=2.0, W_GOAL=10.0
- Tournament selection (size 3) + Gaussian mutation (σ=0.3, per-gene prob MUTATION_INDPB=0.05)
- Crossover: standard **two-point** crossover (not blend/BLX)
- (μ+λ) strategy: keep top MU=5 as elites, generate LAMBDA_=5 offspring each generation; `run_evolution()` accepts `population_size`, `mu`, `lambda_` params — mu/lambda_ default to 50/50 split

## Conventions
- Type hints on all function signatures
- Docstrings on all public functions
- Config values go in config.py, never hardcoded
- Each module should be testable independently
- Use numpy random Generator (not legacy np.random)
- Print/log generation number, best fitness, avg fitness each generation

## Current Phase
Phase 4: Scaling Up (complete — NEAT-style topology evolution implemented)

## What's Done
- [x] Init project: folder structure, requirements.txt, virtual env, __init__.py files
- [x] Implement config.py with all hyperparameters
- [x] Implement network.py: feedforward NN with numpy (forward pass only)
- [x] Implement genome.py: create/mutate/crossover weight vectors via DEAP
- [x] Implement environment.py: RLGym wrapper for fixed goal-scoring scenario
- [x] Implement fitness.py: layered fitness (proximity + touch + ball velocity + goal)
- [x] Implement evolution.py: DEAP (μ+λ) loop with elitism, tournament selection, crossover + mutation
- [x] Run first evolution: 10 individuals, 50 generations — fitness improved 69k → 157k (confirmed working)
- [x] Created run_evolution.py entry point; saves stats JSON + best genome .npy to experiments/runs/
- [x] Updated CLAUDE.md with design changes discovered during implementation (corrected FixedTeamSizeMutator params, crossover type, obs layout, mutation params, agent ID, reward strategy)
- [x] Implemented viz/trajectory.py: record_episode() + plot_trajectory() + visualize_best_genome(); CLI: `python -m viz.trajectory --genome <path> [--save out.png]`
- [x] Implemented viz/dashboard.py: plot_fitness_dashboard() + visualize_stats(); CLI: `python -m viz.dashboard --stats <path> [--save out.png]`; plots best/avg/worst per generation with shaded band and peak annotation
- [x] Implemented viz/rlviser_replay.py: replay_genome() runs a live 3D episode in RLViser; CLI: `python -m viz.rlviser_replay --genome <path> [--speed 1.0]`; uses RLViserRenderer passed via RLGym renderer= param; step delay = TICK_SKIP/120 / speed
- [x] Mutation rate sweep experiment: `mutate()` accepts optional `sigma` param; `run_evolution()` accepts `mutation_sigma` + `n_generations` params; `experiments/mutation_rate_sweep.py` runs σ ∈ {0.1, 0.3, 0.5, 1.0}, saves per-run JSON + best genome .npy + combined JSON + comparison plot; CLI: `python -m experiments.mutation_rate_sweep [--generations N] [--save out.png]`
- [x] Population size sweep experiment: `run_evolution()` now accepts `population_size`, `mu`, `lambda_` params (mu/lambda_ default to 50/50 split of pop_size); `experiments/population_size_sweep.py` runs pop ∈ {5, 10, 20, 50}, saves per-run JSON + best genome .npy + combined JSON + comparison plot; CLI: `python -m experiments.population_size_sweep [--generations N] [--save out.png]`
- [x] Fitness weight ratio sweep experiment: `compute_fitness()` now accepts optional `w_proximity`, `w_touch`, `w_ball_vel`, `w_goal` kwargs (defaults to config values); `run_evolution()` accepts `fitness_weights` dict param threaded to `evaluate()`; `experiments/fitness_weight_sweep.py` tests 5 configs (baseline, goal_heavy, touch_heavy, proximity_heavy, balanced), saves per-run JSON + best genome .npy + combined JSON + 2×2 comparison plot (raw + normalised); CLI: `python -m experiments.fitness_weight_sweep [--generations N] [--save out.png]`
- [x] Add logging to JSON for experiment comparison: `src/logger.py` implements `ExperimentLogger` (captures metadata + per-gen stats, saves structured JSON with experiment_name, timestamp, duration_s, config dict, final_best_fitness, generations list) + `load_log()` + `compare_logs()` (prints side-by-side summary table + config diff); `run_evolution.py` updated to use `ExperimentLogger`; `experiments/compare_runs.py` CLI tool: `python -m experiments.compare_runs path1.json path2.json ...` or `--glob PATTERN`
- [x] Save/load best genomes to disk: `src/genome.py` gains `save_genome(genome, path) → Path`, `load_genome(path) → np.ndarray` (validates shape, raises FileNotFoundError/ValueError), and `genome_to_individual(genome) → Individual` (numpy→DEAP round-trip); `run_evolution.py` uses `save_genome`; `viz/trajectory.py` and `viz/rlviser_replay.py` use `load_genome` instead of raw `np.load`

- [x] Randomized ball/car starting positions: `RandomizedScenarioMutator` added to `environment.py`; samples car x/y from `CAR_SPAWN_X_RANGE`/`CAR_SPAWN_Y_RANGE` (blue half), random yaw ∈ [-π, π], ball x/y from `BALL_SPAWN_X_RANGE`/`BALL_SPAWN_Y_RANGE`; ranges defined in `config.py`; `GoalScoringEnv(randomize=True)` and `make_env(randomize=True)` default to randomised spawns; pass `randomize=False` to restore fixed scenario; 12 new unit tests added

- [x] Kickoff scenario: `KickoffScenarioMutator` added to `environment.py`; randomly selects one of 5 standard Rocket League kickoff positions (right corner, left corner, right back, left back, back centre); car faces ball at centre each episode; ball spawns at (0, 0, 93) with zero velocity; boost set to `KICKOFF_BOOST=33.0`; `KICKOFF_POSITIONS` (list of (x,y,z,yaw) tuples, yaw via `math.atan2`) added to `config.py`; `GoalScoringEnv` and `make_env` extended with `scenario: str` param (`"random"`, `"fixed"`, `"kickoff"`); legacy `randomize` bool preserved for backward compat; 10 unit tests + 4 integration tests added (42 total passing)
- [x] 1v1 coevolution: `TwoPlayerScenarioMutator` (symmetric kickoff for both cars; orange mirrors blue: x,y negated, yaw+π), `TwoPlayerObs` (20-dim obs per car; orange gets y-axis-mirrored obs so same genome controls both sides — y-mirror: pos/vel negate y, ang_vel negate x,z, euler negate yaw), `OneVsOneEnv` (1v1 wrapper; `run_episode(blue_net, orange_net) → (blue_stats, orange_stats)`; who scored inferred from ball_pos_y at termination) added to `environment.py`; `src/coevolution.py` implements `evaluate_coevo()` (individual plays as blue against n_opponents random opponents) and `run_coevolution()` ((μ+λ) loop with coevolutionary fitness); `COEVO_N_OPPONENTS=3` added to `config.py`; `run_coevolution.py` entry point saves stats JSON + best genome .npy; all 73 existing tests still pass
- [x] Larger networks / NEAT-style topology evolution: `FlexibleNeuralNetwork(genome, layer_sizes)` + `genome_size_for_arch(layer_sizes)` added to `network.py`; supports arbitrary hidden layer counts/sizes (ReLU hidden, tanh output); `genome.py` gains `create_individual_for_arch()` (Individual with `.layer_sizes` attr), `add_neuron_to_genome()` / `remove_neuron_from_genome()` (resize genome when adding/removing last neuron from a hidden layer), `topology_mutate()` (probabilistic structural mutation), `save_neat_genome()` / `load_neat_genome()` (.npz); NEAT config constants in `config.py` (NEAT_INITIAL_HIDDEN=16, NEAT_MIN_HIDDEN=4, NEAT_MAX_HIDDEN=128, NEAT_TOPOLOGY_ADD_PROB=0.05, NEAT_TOPOLOGY_REMOVE_PROB=0.03); `src/neat_evolution.py` implements `run_neat_evolution()` — (μ+λ) loop with architecture-aware crossover (same-arch only) + topology mutations, tracks dominant architecture per generation; `experiments/network_architecture_sweep.py` compares 5 fixed architectures (small/default/medium/large/deep); `run_neat.py` entry point (CLI: `--generations`, `--hidden`, `--population`, `--layers`); 25 new tests, 98 total passing

## Known Issues
- `EPISODE_TIMEOUT` in config.py is defined but not used; truncation is handled by `StepLimitCondition`