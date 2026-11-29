# Author: Cameron Goit (cgoit092@mtroyal.ca) & Tel Duke

import numpy as np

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

if __name__ == '__main__':
    from gridworld import GridWorld
    world = GridWorld(size=5, state_includes_location=False, state_includes_sensory=True)
    state = world.reset()
    print(state)
    print(state_to_features(state))