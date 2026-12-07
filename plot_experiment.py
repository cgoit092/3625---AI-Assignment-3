# Author: Tel Duke & Cameron Goit
"""
Plots the results of experiment.py (reads results.npy):
  - fig_comparison.png: fitness and innate fitness, GA + learning vs. GA alone (mean over seeds)
  - fig_assimilation.png: key weights over generations, genome value vs. learned value
"""
import numpy as np
import matplotlib.pyplot as plt
from agent import ACTIONS, FEATURE_NAMES

results = np.load('results.npy', allow_pickle=True).item()
KEY_WEIGHTS = [('right', 'hazard_right'), ('down', 'hazard_down')]


def mean_over_seeds(condition, key):
    """average one history entry over all seeds of a condition"""
    runs = results[condition]
    return np.mean([np.array(runs[seed][key]) for seed in runs], axis=0)


# Figure 1: GA + learning vs. GA alone
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for condition in results:
    axes[0].plot(mean_over_seeds(condition, 'mean_fitness'), label=condition)
    axes[1].plot(mean_over_seeds(condition, 'mean_innate_fitness'), label=condition)
axes[0].set_title('mean fitness')
axes[1].set_title('mean innate fitness (learning switched off)')
for ax in axes:
    ax.set_xlabel('generation')
    ax.legend()
axes[0].set_ylabel('total lifetime reward')
plt.tight_layout()
plt.savefig('fig_comparison.png', dpi=120)

# Figure 2: assimilation (GA + learning only, since in GA alone genome = learned weights)
genome = mean_over_seeds('GA + learning', 'mean_genome')
learned = mean_over_seeds('GA + learning', 'mean_learned_weights')
fig, axes = plt.subplots(1, len(KEY_WEIGHTS), figsize=(10, 4))
for ax, (action, feature) in zip(axes, KEY_WEIGHTS):
    i, j = ACTIONS.index(action), FEATURE_NAMES.index(feature)
    ax.plot(genome[:, i, j], label='genome (inherited)')
    ax.plot(learned[:, i, j], label='after learning')
    ax.set_title(f'{action} x {feature}')
    ax.set_xlabel('generation')
    ax.legend()
axes[0].set_ylabel('mean weight')
plt.tight_layout()
plt.savefig('fig_assimilation.png', dpi=120)

# numbers for the abstract
for action, feature in KEY_WEIGHTS:
    i, j = ACTIONS.index(action), FEATURE_NAMES.index(feature)
    gap = np.abs(learned[:, i, j] - genome[:, i, j])
    print(f'{action} x {feature}: gap {gap[0]:.2f} at gen 0 -> {gap[-1]:.2f} at last gen')
for condition in results:
    print(f'{condition}: final innate fitness {mean_over_seeds(condition, "mean_innate_fitness")[-1]:.1f}')
plt.show()
