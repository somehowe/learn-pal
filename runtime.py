from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    names: tuple[str, ...] # tuple arbitrary num of strings
    mass: np.ndarray # numpy array

    def axis(self, name):
        return self.names.index(name)

    def add_independent(self, name, probs):
        if name in self.names:
            raise ValueError(f"{name} already exists")
        probs = np.array(probs, dtype=float)
        names = (name,) + self.names
        mass = np.multiply.outer(probs, self.mass)
        return State(names, mass)
    
if __name__ == "__main__":
    start = State((), np.array(1.0))

    prize = start.add_independent(
        "prize", [0.5, 0.3, 0.2]
    )

    game = prize.add_independent(
        "bonus", [0.8, 0.2]
    )

    print(game.names)
    print(game.mass.shape)
    print(game.mass)
    print(game.mass.sum())