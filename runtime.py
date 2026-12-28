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

    # create a corresponding values array for a name
    def values(self, name):
        i = self.axis(name)
        # give every dimension length one except
        # the dim of variable we are interested in
        shape = [1] * self.mass.ndim
        shape[i] = self.mass.shape[i]
        line = np.arange(shape[i]).reshape(shape)
        return np.broadcast_to(line, self.mass.shape)

    # eliminates a random variable by summing over
    # all of its values
    def marginalize(self, name):
        i = self.axis(name)
        name = self.names[:i] + self.names[i + 1:]
        mass = self.mass.sum(axis=i)
        return State(name, np.asarray(mass))
    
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
    prize_values = game.values("prize")
    bonus_values = game.values("bonus")
    print(prize_values)
    print(bonus_values)
    total = prize_values + bonus_values
    print(total)
    keep = total >= 2
    print(keep)
    probability = game.mass[keep].sum()
    print(probability) # all that is left
    original = game.marginalize("bonus")
    print(original.names)
    print(original.mass)