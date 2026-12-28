from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    names: tuple[str, ...] # tuple arbitrary num of strings
    mass: np.ndarray # numpy array

    def axis(self, name):
        return self.names.index(name)

if __name__ == "__main__":
    # no variables, possible worlds only 1 so mass is 1
    start = State((), np.array(1.0))
    print(start.names)
    print(start.mass)
    print(start.mass.shape)