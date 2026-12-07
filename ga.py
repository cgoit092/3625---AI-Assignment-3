# Author: Cameron Goit & Tel Duke
"""
Genetic algorithm that evolves the starting weights (genome) of LinearQAgent.
Baldwinian: agents can learn during their lifetime, but only their STARTING weights
are passed on to children. Learned weights are thrown away when the agent dies.
"""
import random
import numpy as np
from gridworld import GridWorld
from agent import LinearQAgent, ACTIONS, FEATURE_NAMES

GENOME_SHAPE = (len(ACTIONS), len(FEATURE_NAMES))

WORLD_SETTINGS = dict(size=10, wall_probability=0.2, hazard_probability=0.1,
                      state_includes_location=False, state_includes_sensory=True,
                      randomize_each_trial=True)

def evaluate(genome, world_seed, lifespan, learn=True, rng=None):
    """
    Run one lifetime from this start. (total reward = fitness, the weights the agent ended its life with)
    """
    random.seed(world_seed)
    world = GridWorld(**WORLD_SETTINGS)
    agent = LinearQAgent(initial_weights=genome, rng=rng)
    rewards = agent.live(world, lifespan, learn=learn)
    return sum(rewards), agent.weights

def evaluate_on_grids(genome, world_seeds, lifespan, learn=True, rng=None):
    """
    Run one lifetime on each grid and average, so one lucky/unlucky grid doesn't decide fitness.
    Returns (mean fitness, mean of the learned weights)
    """
    results = [evaluate(genome, world_seed, lifespan, learn=learn, rng=rng) for world_seed in world_seeds]
    fitness = np.mean([f for f, _ in results])
    weights = np.mean([w for _, w in results], axis=0)
    return fitness, weights

def tournament_select(population, fitnesses, tournament_size, rng):
    """Pick the fittest of a few genomes"""
    contestants = rng.choice(len(population), size=tournament_size, replace=False)
    winner = max(contestants, key=lambda i: fitnesses[i])
    return population[winner]

def crossover(parent1, parent2, rng):
    """Each weight is copied from one parent or the other"""
    mask = rng.random(GENOME_SHAPE) < 0.5
    return np.where(mask, parent1, parent2)

def mutate(genome, mutation_rate, mutation_size, rng):
    """Add small random noise to each weight with probability mutation_rate"""
    mask = rng.random(GENOME_SHAPE) < mutation_rate
    noise = rng.normal(0, mutation_size, GENOME_SHAPE)
    return genome + mask * noise

def run_ga(generations=20, population_size=30, lifespan=2000, learn=True,
           tournament_size=3, mutation_rate=0.1, mutation_size=0.1, elites=2, seed=0,
           grids_per_genome=3, verbose=True):
    """
    Evolve a population. If learn param is false, agents never learn (the "GA alone" control)
    Each genome is tested on grids_per_genome different grids and its fitness is the average
    Returns a dict of lists (one entry per generation)
    """
    rng = np.random.default_rng(seed)
    population = [rng.normal(0, 0.1, GENOME_SHAPE) for _ in range(population_size)]

    history = {'best_fitness': [], 'mean_fitness': [], 'mean_innate_fitness': [],
               'mean_genome': [], 'mean_learned_weights': []}

    for gen in range(generations):
        # every agent in a generation lives in the same grids, so fitness is comparable
        world_seeds = [seed * 100_000 + gen * 10 + k for k in range(grids_per_genome)]

        fitnesses, learned_weights, innate_fitnesses = [], [], []
        for genome in population:
            fitness, final_weights = evaluate_on_grids(genome, world_seeds, lifespan, learn=learn, rng=rng)
            innate, _ = evaluate_on_grids(genome, world_seeds, lifespan, learn=False, rng=rng)
            fitnesses.append(fitness)
            learned_weights.append(final_weights)
            innate_fitnesses.append(innate)

        history['best_fitness'].append(max(fitnesses))
        history['mean_fitness'].append(np.mean(fitnesses))
        history['mean_innate_fitness'].append(np.mean(innate_fitnesses))
        history['mean_genome'].append(np.mean(population, axis=0))
        history['mean_learned_weights'].append(np.mean(learned_weights, axis=0))
        if verbose:
            print(f'gen {gen:3d}: best {max(fitnesses):5.0f}    mean {np.mean(fitnesses):7.1f}  '
                  f'mean innate (no learning) {np.mean(innate_fitnesses):7.1f}')

        # next generation: keep the best few unchanged, breed the rest from their STARTING weights
        ranked = np.argsort(fitnesses)[::-1]
        next_population = [population[i].copy() for i in ranked[:elites]]
        while len(next_population) < population_size:
            parent1 = tournament_select(population, fitnesses, tournament_size, rng)
            parent2 = tournament_select(population, fitnesses, tournament_size, rng)
            child = mutate(crossover(parent1, parent2, rng), mutation_rate, mutation_size, rng)
            next_population.append(child)
        population = next_population

    return history

if __name__ == '__main__':
    history = run_ga(generations=20)
    np.save('ga_history.npy', history, allow_pickle=True)
