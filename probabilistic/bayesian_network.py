"""Discrete Bayesian Network with inference by enumeration.
Classic 'Sprinkler' network:  Cloudy -> Sprinkler, Cloudy -> Rain, {Sprinkler,Rain} -> WetGrass."""
from itertools import product

# CPTs: P(node=True | parent assignment)
NET = {
    "Cloudy":    ((), {(): 0.5}),
    "Sprinkler": (("Cloudy",), {(True,): 0.1, (False,): 0.5}),
    "Rain":      (("Cloudy",), {(True,): 0.8, (False,): 0.2}),
    "WetGrass":  (("Sprinkler", "Rain"), {(True, True): 0.99, (True, False): 0.9,
                                          (False, True): 0.9, (False, False): 0.0}),
}
ORDER = ["Cloudy", "Sprinkler", "Rain", "WetGrass"]


def joint(assign):
    p = 1.0
    for var in ORDER:
        parents, cpt = NET[var]
        pt = cpt[tuple(assign[q] for q in parents)]
        p *= pt if assign[var] else (1 - pt)
    return p


def query(target, evidence):
    """P(target=True | evidence) by summing the joint over hidden variables."""
    hidden = [v for v in ORDER if v != target and v not in evidence]
    num = den = 0.0
    for values in product([True, False], repeat=len(hidden)):
        assign = {**evidence, **dict(zip(hidden, values))}
        for tv in (True, False):
            assign[target] = tv
            p = joint(assign)
            den += p
            if tv:
                num += p
    return num / den


if __name__ == "__main__":
    print(f"P(Rain | WetGrass=T)              = {query('Rain', {'WetGrass': True}):.3f}")
    print(f"P(Rain | WetGrass=T, Sprinkler=T) = "
          f"{query('Rain', {'WetGrass': True, 'Sprinkler': True}):.3f}  <- explaining away")
