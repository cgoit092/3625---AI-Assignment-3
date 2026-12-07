# Author: Cameron Goit (cgoit092@mtroyal.ca) & Tel Duke
"""
Main experiment: runs the GA several times (different random seeds) under two conditions,
  - 'GA + learning': agents learn during their lifetime, only starting weights are inherited
  - 'GA alone':      agents never learn (control)
and saves every run's history to results.npy for plotting.
"""
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from ga import run_ga

CONDITIONS = {'GA + learning': True, 'GA alone': False}
SEEDS = [0, 1, 2, 3, 4]
GENERATIONS = 50


def run_one(job):
    """Run one complete GA. job = (condition name, learn flag, seed)"""
    condition, learn, seed = job
    start = time.time()
    history = run_ga(generations=GENERATIONS, learn=learn, seed=seed, verbose=False)
    print(f'finished {condition:14s} seed {seed}  ({time.time() - start:.0f} s)  '
          f'final innate fitness {history["mean_innate_fitness"][-1]:.1f}', flush=True)
    return condition, seed, history


if __name__ == '__main__':
    jobs = [(condition, learn, seed) for condition, learn in CONDITIONS.items() for seed in SEEDS]
    print(f'running {len(jobs)} GA runs of {GENERATIONS} generations...', flush=True)

    # each run is independent, so they can run in parallel on separate CPU cores
    results = {condition: {} for condition in CONDITIONS}
    with ProcessPoolExecutor() as pool:
        for condition, seed, history in pool.map(run_one, jobs):
            results[condition][seed] = history

    np.save('results.npy', results, allow_pickle=True)
    print('saved results.npy')
