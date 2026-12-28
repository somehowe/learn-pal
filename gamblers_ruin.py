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

if __name__ == "__main__":
    p_win = 0.45
    state = np.zeros(7)
    state[3] = 1.0

    for turn in range(1, 21):
        state = step(state, p_win)
        print(f"Round {turn}")
        print(state.round(6))

    print(f"Ruin: {state[0]:.2%}")
    print(f"Reached 6: {state[6]:.2%}")
    # 1 to 6 non-inclusive
    print(f"Still playing: {state[1:6].sum():.2%}")