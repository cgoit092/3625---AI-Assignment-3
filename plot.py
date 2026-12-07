# Author: Tel Duke & Cameron Goit
import numpy as np
import matplotlib.pyplot as plt
from agent import ACTIONS, FEATURE_NAMES

history = np.load('ga_history.npy', allow_pickle=True).item()
last = len(history['mean_fitness']) - 1

# Figure 1: fitness over generations
plt.figure(figsize=(7, 4))
plt.plot(history['mean_fitness'], label='mean fitness (with learning)')
plt.plot(history['mean_innate_fitness'], label='mean innate fitness (learning switched off)')
plt.xlabel('generation')
plt.ylabel('total lifetime reward')
plt.legend()
plt.title('GA + learning: fitness over generations')
plt.tight_layout()
plt.savefig('fig_fitness.png', dpi=120)

# Figure 2: genome vs learned weights
panels = [('genome, generation 0', history['mean_genome'][0]),
          ('after learning, generation 0', history['mean_learned_weights'][0]),
          (f'genome, generation {last}', history['mean_genome'][last])]
limit = max(abs(m).max() for _, m in panels)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, (title, matrix) in zip(axes, panels):
    image = ax.imshow(matrix, cmap='RdBu', vmin=-limit, vmax=limit)
    ax.set_title(title)
    ax.set_xticks(range(len(FEATURE_NAMES)))
    ax.set_xticklabels(FEATURE_NAMES, rotation=90)
    ax.set_yticks(range(len(ACTIONS)))
    ax.set_yticklabels(ACTIONS)
fig.colorbar(image, ax=axes, label='mean weight (red = avoid, blue = prefer)')
plt.savefig('fig_weights.png', dpi=120, bbox_inches='tight')
plt.show()
