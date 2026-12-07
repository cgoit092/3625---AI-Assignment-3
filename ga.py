# Author: Cameron Goit & Tel Duke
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
    mask = rng.random(GENOME_SHAPE) < mutation_rate
    noise = rng.normal(0, mutation_size, GENOME_SHAPE)
    return genome + mask * noise

def run_ga(generations=20, population_size=30, lifespan=2000, learn=True,
           tournament_size=3, mutation_rate=0.1, mutation_size=0.1, elites=2, seed=0):
    """
    Evolve a population. If learn param is false, agents never learn (the "GA alone" control)
    Returns a dict of lists (one entry per generation)
    """
    rng = np.random.default_rng(seed)
    population = [rng.normal(0, 0.1, GENOME_SHAPE) for _ in range(population_size)]

    history = {'best_fitness': [], 'mean_fitness': [], 'mean_innate_fitness': [],
               'mean_genome': [], 'mean_learned_weights': []}

    for gen in range(generations):
        # every agent in a generation lives in the same sequence of grids, do fitness is comparable
        world_seed = seed * 100_000 + gen

        fitnesses, learned_weights, innate_fitnesses = [], [], []
        for genome in population:
            fitness, final_weights = evaluate(genome, world_seed, lifespan, learn=learn, rng=rng)
            innate, _ = evaluate(genome, world_seed, lifespan, learn=False, rng=rng)
            fitnesses.append(fitness)
            learned_weights.append(final_weights)
            innate_fitnesses.append(innate)

        history['best_fitness'].append(max(fitnesses))
        history['mean_fitness'].append(np.mean(fitnesses))
        history['mean_innate_fitness'].append(np.mean(innate_fitnesses))
        history['mean_genome'].append(np.mean(population, axis=0))
        history['mean_learned_weights'].append(np.mean(learned_weights, axis=0))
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

# First tests
"""
if __name__ == '__main__':
    rng = np.random.default_rng(0)

    # crossover of an all-1 parent and an all-(-1) parent should be roughly half of each
    child = crossover(np.ones(GENOME_SHAPE), -np.ones(GENOME_SHAPE), rng)
    print('crossover: fraction from parent 1 =', (child == 1).mean())

    # mutation: about 10% of the 52 weights should change
    mutated = mutate(np.zeros(GENOME_SHAPE), 0.1, 0.1, rng)
    print('mutate: weights changed =', (mutated != 0).sum(), 'of', mutated.size)

    # tournament: genmoes 0..9 with fitness 0..9 -- winners should average well above 4.5
    population = [np.full(GENOME_SHAPE, i) for i in range(10)]
    wins = [tournament_select(population, list(range(10)), 3, rng)[0, 0] for _ in range(1000)]
    print('tournament: average winner =', np.mean(wins), '(a random pick would average 4.5)')

    # evaluate: the same genome and seeds should giv ethe same fitness both times
    f1, _ = evaluate(np.zeros(GENOME_SHAPE), 7, 2000, rng=np.random.default_rng(0))
    f2, _ = evaluate(np.zeros(GENOME_SHAPE), 7, 2000, rng=np.random.default_rng(0))
    print('evaluate: fitness', f1, '| repeated:', f2)
"""