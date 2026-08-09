"""Eclat: depth-first frequent itemset mining on the *vertical* layout.
Each item maps to its TID-set; support(A∪B) = |tids(A) ∩ tids(B)|."""


def eclat(transactions, min_support=0.3):
    n = len(transactions)
    min_count = min_support * n
    tids = {}
    for tid, t in enumerate(transactions):
        for item in t:
            tids.setdefault(frozenset([item]), set()).add(tid)
    frequent = {}

    def dfs(prefix_items):
        items = sorted(prefix_items, key=lambda s: sorted(s)[0] if s else "")
        for i, (A, ta) in enumerate(items):
            frequent[A] = len(ta) / n
            ext = []
            for B, tb in items[i + 1:]:
                inter = ta & tb                               # intersection = support count
                if len(inter) >= min_count:
                    ext.append((A | B, inter))
            if ext:
                dfs(ext)

    start = [(s, t) for s, t in tids.items() if len(t) >= min_count]
    dfs(sorted(start, key=lambda x: sorted(x[0])))
    return frequent


if __name__ == "__main__":
    from unsupervised.association_rules.apriori import DEMO
    F = eclat(DEMO, 0.4)
    for s, sup in sorted(F.items(), key=lambda x: -x[1]):
        print(set(s), round(sup, 2))
