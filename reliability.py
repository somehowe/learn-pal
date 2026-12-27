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

if __name__ == "__main__":
    result = enumerate_system(0.8, 0.6, "or")
    print(result)