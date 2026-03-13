# Tasks

## Phase 1: Core Setup
- [x] Init project: create folder structure, requirements.txt, virtual env
- [x] Implement config.py with all hyperparameters
- [x] Implement network.py: feedforward NN with numpy (forward pass only)
- [x] Implement genome.py: create/mutate/crossover weight vectors via DEAP
- [x] Implement environment.py: RLGym wrapper for fixed goal-scoring scenario
- [x] Implement fitness.py: layered fitness (proximity + touch + ball velocity + goal)
- [x] Implement evolution.py: DEAP evolutionary loop tying everything together
- [x] Run first evolution: 10 individuals, 50 generations, verify fitness improves
- [x] Update CLAUDE.md with any design changes discovered during implementation

## Phase 2: Visualization
- [x] trajectory.py: 2D top-down plot of best individual's episode (car + ball paths)
- [x] dashboard.py: fitness over generations (best, avg, worst per gen)
- [x] Test RLViser 3D replay of best individual

## Phase 3: Experiments & Tuning
- [x] Experiment: mutation rate sweep (σ = 0.1, 0.3, 0.5, 1.0)
- [x] Experiment: population size sweep (5, 10, 20, 50)
- [x] Experiment: different fitness weight ratios
- [x] Add logging to JSON for experiment comparison
- [x] Save/load best genomes to disk

## Phase 4: Scaling Up
- [x] Randomized ball/car starting positions
- [x] Kickoff scenario
- [x] 1v1 coevolution (population plays against itself)
- [x] Larger networks / NEAT-style topology evolution (optional)

## Notes
- Claude Code sessions: one task or small group per session
- After each session: ask Claude to update CLAUDE.md and check off tasks
- Use `/compact` mid-session if context gets heavy