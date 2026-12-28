import numpy as np

def step(state, p_win):
    # dynamic programming
    after = np.zeros(7)
    after[0] = state[0]
    after[6] = state[6]
    for coins in range(1, 6):
        mass = state[coins]
        after[coins - 1] += mass * (1 - p_win)
        after[coins + 1] += mass * p_win
    return after

def transition_matrix(p_win):
    T = np.zeros((7, 7))
    T[0, 0] = 1.0
    T[6, 6] = 1.0
    # 1 to 6 not including 6
    for coins in range(1, 6):
        T[coins - 1, coins] = 1 - p_win
        T[coins + 1, coins] = p_win
    return T

if __name__ == "__main__":
    p_win = 0.45
    state = np.zeros(7)
    state[3] = 1.0

    T = transition_matrix(p_win)
    for turn in range(1, 21):
        # matrix multiplication
        # Equivalent to (T * state[None, :]).sum(axis=1)
        after = T @ state
        np.testing.assert_allclose(after, step(state, p_win))
        state = after

    print(f"Ruin: {state[0]:.2%}")
    print(f"Reached 6: {state[6]:.2%}")
    # 1 to 6 non-inclusive
    print(f"Still playing: {state[1:6].sum():.2%}")