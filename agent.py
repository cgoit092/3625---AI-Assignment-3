# Author: Cameron Goit (cgoit092@mtroyal.ca) & Tel Duke

import numpy as np
import random
import matplotlib.pyplot as plt
from gridworld import GridWorld

# The 4 actions in the same order the gridworld file uses
ACTIONS = ['up', 'right', 'down', 'left']

# 12 sensory feature names in a fixed order, then 'bias'
FEATURE_NAMES = [
    'wall_up',      'hazard_up',    'goal_up',
    'wall_right',   'hazard_right', 'goal_right',
    'wall_down',    'hazard_down',  'goal_down',
    'wall_left',    'hazard_left',  'goal_left',
    'bias',
]

def state_to_features(state: dict) -> np.ndarray:
    """Convert the gridworld's state dict into a feature vector, ordered by FEATURE_NAMES."""
    features = []
    for name in FEATURE_NAMES:
        if name == 'bias':
            features.append(1.0)
        else:
            features.append(state[name])
    return np.array(features, dtype=float)

class LinearQAgent:
    """
    A Q-learning agent that uses linear function approximation.
    Q(s, a) = weights[a] . features(s)
    """

    def __init__(self, initial_weights=None, learning_rate=0.1, discount=0.9, epsilon=0.1, rng=None):
        if initial_weights is None:
            initial_weights = np.zeros((len(ACTIONS), len(FEATURE_NAMES)))

        # keep the genome separate from the weights that change during learning
        self.initial_weights = np.array(initial_weights, dtype=float).copy()
        self.weights = self.initial_weights.copy()

        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.rng = rng if rng is not None else np.random.default_rng()

    def q_values(self, features):
        """Q-value of every action in this state: one weighted sum per action."""
        return self.weights @ features

    def select_action(self, features):
        """epsilon-greedy: random action with probability epsilon, otherwise the best one"""
        if self.rng.random() < self.epsilon:
            return int (self.rng.integers(len(ACTIONS)))
        q = self.q_values(features)
        best = np.flatnonzero(q == q.max())     # every action tied for the highest Q
        return int(self.rng.choice(best))       # break ties randomly

    def update(self, features, action, reward, next_features, done):
        """TD update: nudge the chosen action's weights to shrink the prediction error."""
        if done:
            target = reward     # reached the goal: the episode is over, nothing to look ahead to
        else:
            target = reward + self.discount * self.q_values(next_features).max()
        td_error = target - self.q_values(features)[action]
        self.weights[action] += self.learning_rate * td_error * features

    def live(self, world, lifespan, learn=True):
        """Run the agent for a fixed number of steps (lifetime)"""
        rewards = []
        features = state_to_features(world.reset())
        for _ in range(lifespan):
            action = self.select_action(features)
            next_state, reward = world.step(ACTIONS[action])
            next_features = state_to_features(next_state)
            if learn:
                done = reward == 1      # the gridworld only gives +1 at the goal
                self.update (features, action, reward, next_features, done)
            rewards.append(reward)
            features = next_features
        return rewards

if __name__ == '__main__':
    LIFESPAN = 5000
    for size in [5, 10]:
        for learn in [False, True]:
            random.seed(0)
            world = GridWorld(size=size, state_includes_location=False, state_includes_sensory=True, randomize_each_trial=True)
            agent = LinearQAgent(rng=np.random.default_rng(0))
            rewards = agent.live(world, LIFESPAN, learn=learn)
            label = f'size {size}, ' + ('learning' if learn else 'no learning')
            print(f'{label}: total reward {sum(rewards)}, goals {rewards.count(1)}, hazard steps {rewards.count(-1)}')
            plt.plot(np.cumsum(rewards), label=label)

    plt.xlabel('step')
    plt.ylabel('cumulative reward')
    plt.legend()
    plt.title('Linear Q-learning agent, starting from all-zero weights')
    plt.savefig('learning_curve.png', dpi=120)
    plt.show()

# first test used to test state_to_features, prints one state
# if __name__ == '__main__':
#    world = GridWorld(size=5, state_includes_location=False, state_includes_sensory=True)
#    state = world.reset()
#    print(state)
#    print(state_to_features(state))

