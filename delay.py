import numpy as np

from runtime import State, normalize_scores

# return with only the observed kept
# 0 them out basically
def infer_rain(rain, scores, observed):
    joint = rain.sample("delay", scores)

    mask = joint.values("delay") == observed

    # zeros out all the false ones
    kept = joint.condition(mask)

    # eliminates a dimension
    return kept.marginalize("delay")

def infer_direct(rain, scores, observed):
    probs = normalize_scores(scores)

    if not 0 <= observed < len(probs):
        raise ValueError("Unknown delay value")

    # we just select second row directly
    likelihood = probs[observed]

    # still gets us back to og
    mass = rain.mass * likelihood

    return State(rain.names, mass)

if __name__ == "__main__":
    start = State((), np.array(1.0))

    rain = start.add_independent("rain", [0.9, 0.1])

    # multiply be 0.9 down columns on left
    # we are giving probabilities given rain
    # will get normalized based on the columns
    scores = np.array([
        [7, 3],
        [3, 7],
    ])

    late = infer_rain(rain, scores, 1)

    print("Mass", late.mass)
    print("Evidence", late.evidence())
    print("Posterior", late.posterior())

    print(f"Rain given a late train: {late.posterior()[1]:.2%}")
    direct = infer_direct(rain, scores, 1)

    np.testing.assert_allclose(direct.mass, late.mass)

    print("Both methods agree")
