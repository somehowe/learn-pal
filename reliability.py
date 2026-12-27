import numpy as np

def enumerate_system(pa, pb, rule):
    if rule not in ("or", "xor"):
        raise ValueError("Use or or xor")

    success = 0.0
    a_mass = 0.0 # P(A and S)
    b_mass = 0.0

    for a in (0, 1):
        for b in (0, 1):
            wa = pa if a else 1 - pa
            wb = pb if b else 1 - pb

            mass = wa * wb

            count = a + b

            if rule == "or":
                # 1 or more is what we want
                keep = count >= 1 # conditioning
            else:
                # xor needs only one
                keep = count == 1
            if not keep:
                # keep going this wouldn't change anything
                # we don't want to add it
                # discard if it contradicts
                continue
            success += mass
            # marginalize a and b given S
            if a:
                a_mass += mass
            if b:
                b_mass += mass
    if success == 0:
        raise ValueError("Sucess impossible")
    # normalize values b/c we discarded the others
    return success, a_mass / success, b_mass / success

def tensor_system(pa, pb, rule):
    p_a = np.array([1 - pa, pa])
    p_b = np.array([1 - pb, pb])

    joint = p_a[:, None] * p_b[None, :]

    a, b = np.indices(joint.shape) # indices for each axis
    # keep is creating a boolean mask of which should be 0
    if rule == "or":
        keep = (a + b) >= 1
    elif rule == "xor":
        keep = a != b
    else:
        raise ValueError("Use or or xor")
    kept = joint * keep
    success = kept.sum()
    if success == 0:
        raise ValueError("success is impossible")
    # after observing our success conition of xor or or
    # we create the posterior
    posterior = kept / success
    # the axis you sum over is the variable you eliminate
    by_a = posterior.sum(axis=1)
    by_b = posterior.sum(axis=0)
    # what are a and b 1 on 
    return success, by_a[1], by_b[1]

if __name__ == "__main__":
    print(enumerate_system(0.8, 0.6, "or"))
    print(tensor_system(0.8, 0.6, "or"))