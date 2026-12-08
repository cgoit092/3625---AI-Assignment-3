# Assignment 3: Baldwin effect in a grid world

Tel Duke & Cameron Goit

Agents live in a 10x10 grid world with walls, hazards (-1) and a goal (+1). Each agent is a linear Q-learner: a weight matrix (4 actions x 13 features) maps what it senses around it to a value for each move. A genetic algorithm evolves the starting weights, and agents also learn during their lifetime. Only the starting weights are inherited (Baldwinian, not Lamarckian), so anything learned is lost at death unless evolution builds it into the genome.

## Files

| file | what it does |
|---|---|
| `gridworld.py` | the environment (starter code) |
| `agent.py` | linear Q-learning agent. Run it to see one agent learn from zero weights (`learning_curve.png`) |
| `ga.py` | the genetic algorithm, `run_ga(...)`. Run it for one 20-generation run (`ga_history.npy`) |
| `plot.py` | plots one GA run: `fig_fitness.png`, `fig_weights.png` |
| `experiment.py` | main experiment: 5 seeds x 2 conditions (GA + learning, GA alone) x 50 generations, saves `results.npy` |
| `plot_experiment.py` | plots `results.npy`: `fig_comparison.png`, `fig_assimilation.png` |
| `abstract.md` | 300-word abstract with figures |
| `contributions.md` | who did what |

## How to run

```
pip install numpy matplotlib
python ga.py               # one run (a few minutes)
python plot.py
python experiment.py       # full experiment (10-30 min, uses all CPU cores)
python plot_experiment.py
```
