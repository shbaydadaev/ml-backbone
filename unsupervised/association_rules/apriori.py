"""Apriori: level-wise frequent itemset mining.
Principle: every subset of a frequent itemset is frequent → prune candidates early."""
from itertools import combinations


def apriori(transactions, min_support=0.3):
    T = [frozenset(t) for t in transactions]
    n = len(T)
    support = lambda s: sum(1 for t in T if s <= t) / n
    # L1
    items = sorted({i for t in T for i in t})
    Lk = [frozenset([i]) for i in items if support(frozenset([i])) >= min_support]
    frequent = {s: support(s) for s in Lk}
    k = 2
    while Lk:
        # join step: union pairs from L_{k-1} of size k
        cand = {a | b for a in Lk for b in Lk if len(a | b) == k}
        # prune step: all (k-1)-subsets must be frequent
        cand = [c for c in cand
                if all(frozenset(s) in frequent for s in combinations(c, k - 1))]
        Lk = [c for c in cand if support(c) >= min_support]
        frequent.update({c: support(c) for c in Lk})
        k += 1
    return frequent


def rules(frequent, min_conf=0.6):
    out = []
    for itemset, sup in frequent.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for A in map(frozenset, combinations(itemset, r)):
                conf = sup / frequent[A]
                if conf >= min_conf:
                    B = itemset - A
                    lift = conf / frequent[B]
                    out.append((set(A), set(B), sup, conf, lift))
    return out


DEMO = [["milk", "bread", "eggs"], ["milk", "bread"], ["bread", "eggs"],
        ["milk", "eggs"], ["milk", "bread", "eggs", "beer"], ["bread"], ["milk", "bread"]]

if __name__ == "__main__":
    F = apriori(DEMO, 0.4)
    for A, B, s, c, l in rules(F, 0.7):
        print(f"{A} -> {B}   support={s:.2f} conf={c:.2f} lift={l:.2f}")
