"""FP-Growth: compress transactions into an FP-tree (shared prefixes), then mine
frequent itemsets recursively from conditional trees — no candidate generation."""
from collections import defaultdict


class Node:
    def __init__(self, item, parent):
        self.item, self.parent, self.count, self.children = item, parent, 1, {}


def _build(transactions, min_count):
    counts = defaultdict(int)
    for t in transactions:
        for i in t:
            counts[i] += 1
    freq = {i: c for i, c in counts.items() if c >= min_count}
    order = lambda t: sorted((i for i in t if i in freq), key=lambda i: (-freq[i], i))
    root, links = Node(None, None), defaultdict(list)
    for t in transactions:
        node = root
        for item in order(t):
            if item in node.children:
                node.children[item].count += 1
            else:
                child = Node(item, node)
                node.children[item] = child
                links[item].append(child)
            node = node.children[item]
    return root, links, freq


def _mine(links, freq, min_count, suffix, out, n):
    for item in sorted(freq, key=lambda i: freq[i]):          # least frequent first
        new_set = suffix | {item}
        out[frozenset(new_set)] = freq[item] / n
        # conditional pattern base: prefix paths of every node of `item`
        cond = []
        for node in links[item]:
            path, p = [], node.parent
            while p and p.item is not None:
                path.append(p.item); p = p.parent
            cond.extend([path] * node.count)
        _, clinks, cfreq = _build(cond, min_count)
        if cfreq:
            _mine(clinks, cfreq, min_count, new_set, out, n)


def fp_growth(transactions, min_support=0.3):
    n = len(transactions)
    min_count = min_support * n
    _, links, freq = _build(transactions, min_count)
    out = {}
    _mine(links, freq, min_count, set(), out, n)
    return out


if __name__ == "__main__":
    from unsupervised.association_rules.apriori import DEMO, apriori
    fp = fp_growth(DEMO, 0.4)
    ap = apriori(DEMO, 0.4)
    print("FP-Growth == Apriori results:", fp == ap, f"({len(fp)} frequent itemsets)")
