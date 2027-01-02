from dataclasses import dataclass

import numpy as np

def normalize_scores(scores):
    weights = np.asarray(scores, dtype=float)

    if weights.ndim == 0 or weights.shape[0] == 0:
        raise ValueError("Expected at least one possible outcome")

    # all are finite
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Scores must be finite and nonnegative")

    # safe division to have it be 1 by 2 for when we broadcast
    totals = weights.sum(axis=0, keepdims=True)

    # zeros like the weight array with the same shape and dims
    probs = np.zeros_like(weights)

    np.divide(weights, totals, out=probs, where=totals > 0)

    return probs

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
        # we assume indepenedence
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

    def condition(self, mask):
        # keep the mass of matching outcomes without normalizing it
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.mass.shape:
            raise ValueError("Expected a mask matching the state")
        return State(self.names, self.mass * mask)

    def evidence(self):
        return float(self.mass.sum())

    # updates it with new values once we have done
    # the mask which is basically the thing that gave 
    # us the new information after 
    def posterior(self):
        total = self.evidence()

        if total == 0:
            raise ValueError("Cannot compute a posterior with zero evidence")

        return self.mass / total

    # eliminates a random variable by summing over
    # all of its values
    def marginalize(self, name):
        i = self.axis(name)
        name = self.names[:i] + self.names[i + 1:]
        mass = self.mass.sum(axis=i)
        return State(name, np.asarray(mass))

    def sample(self, name, scores):
        if name in self.names:
            raise ValueError(f"{name} already exists")

        probs = normalize_scores(scores)

        if probs.shape[1:] != self.mass.shape:
            raise ValueError(
                "Score dimensions must match existing state"
            )

        mass = probs * self.mass

        return State((name,) + self.names, mass)
    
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
    print(game.condition(keep).evidence())
    original = game.marginalize("bonus")
    print(original.names)
    print(original.mass)
