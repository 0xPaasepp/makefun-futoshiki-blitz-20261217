"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles (N x N Latin grids with inequality
clues) and writes the unique solved grid for each.

Grading I/O: the batch is the only file in /input/<id>.in and the answer
goes to /output/<id>.out. When /input holds no file (running by hand),
the batch is read from standard input and the answer written to standard
output, so the brief's sample command works locally.

Algorithm, per puzzle:
  * Each cell's possible values are a bitmask (bit v-1 set = value v).
  * Queue-driven propagation: a cell fixed to one value removes that
    value from its row and column; an inequality a < b trims a below
    b's largest possible value and b above a's smallest. Cells are
    only re-queued when they become fixed or one of their bounds moves,
    which is the only time they can force anything new.
  * Hidden singles: in any row or column whose cells changed, a value
    that fits in exactly one cell is placed there. Only changed rows
    and columns are rescanned (tracked as a bitmask).
  * Seeding: inequality endpoints start trimmed (the smaller cell
    cannot be N, the larger cannot be 1) and propagation cascades
    those trims along inequality chains, giving full chain bounds
    before search begins.
  * Search branches on the open cell with the fewest values left
    (MRV), copying the domain list per branch. Values are tried in
    ascending order, except that a cell with more than two values
    tries its rarest-in-row/column values first.

Pure standard library, single file, deterministic.
"""

import os
import sys

# For a domain mask d, LTMASK[d] keeps only values below d's largest
# value (what a cell that must be smaller than a d-cell may hold).
LTMASK = [(1 << (d.bit_length() - 1)) - 1 if d else 0 for d in range(256)]

_tables = {}


def tables(n):
    """Per-size shared tables: peers, row/column units, unit masks,
    and GTMASK[d] = values above d's smallest value."""
    t = _tables.get(n)
    if t is None:
        full = (1 << n) - 1
        peers = []
        units = []
        for r in range(n):
            units.append(tuple(r * n + c for c in range(n)))
        for c in range(n):
            units.append(tuple(r * n + c for r in range(n)))
        for r in range(n):
            for c in range(n):
                peers.append(tuple(
                    [r * n + j for j in range(n) if j != c]
                    + [i * n + c for i in range(n) if i != r]
                ))
        umask = tuple((1 << r) | (1 << (n + c))
                      for r in range(n) for c in range(n))
        gtmask = [full ^ ((1 << ((d & -d).bit_length())) - 1) if d else 0
                  for d in range(256)]
        t = (tuple(peers), tuple(units), umask, gtmask)
        _tables[n] = t
    return t


def solve(n, grid, ineqs):
    """grid: list of n*n ints (0 = empty). ineqs: list of (a, b) cell
    index pairs meaning cell a < cell b. Returns the solved domains
    (each a single-bit mask), or None if unsatisfiable."""
    m = n * n
    full = (1 << n) - 1
    peers, units, umask, gtmask = tables(n)
    ltmask = LTMASK

    gt = [None] * m   # gt[a]: cells that must be greater than a
    lt = [None] * m   # lt[b]: cells that must be smaller than b
    for a, b in ineqs:
        if gt[a] is None:
            gt[a] = [b]
        else:
            gt[a].append(b)
        if lt[b] is None:
            lt[b] = [a]
        else:
            lt[b].append(a)

    dom = [full] * m
    seeds = []
    seen = bytearray(m)
    not_n = full ^ (1 << (n - 1))
    not_1 = full ^ 1
    for a, b in ineqs:
        if dom[a] & ~not_n:
            dom[a] &= not_n
            if not seen[a]:
                seen[a] = 1
                seeds.append(a)
        if dom[b] & ~not_1:
            dom[b] &= not_1
            if not seen[b]:
                seen[b] = 1
                seeds.append(b)
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v - 1)
            if not seen[i]:
                seen[i] = 1
                seeds.append(i)

    def propagate(dom, stack):
        inq = bytearray(m)
        dirty = 0
        for i in stack:
            inq[i] = 1
            dirty |= umask[i]
        pop = stack.pop
        append = stack.append
        while True:
            while stack:
                i = pop()
                inq[i] = 0
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    nb = ~d
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            nd = pd & nb
                            if nd == 0:
                                return False
                            dom[p] = nd
                            dirty |= umask[p]
                            if not inq[p] and (
                                nd & (nd - 1) == 0
                                or (gt[p] and (nd & -nd) > (pd & -pd))
                                or (lt[p] and nd.bit_length() < pd.bit_length())
                            ):
                                inq[p] = 1
                                append(p)
                g = gt[i]
                if g:
                    mask = gtmask[d]
                    for j in g:
                        jd = dom[j]
                        nd = jd & mask
                        if nd != jd:
                            if nd == 0:
                                return False
                            dom[j] = nd
                            dirty |= umask[j]
                            if not inq[j]:
                                inq[j] = 1
                                append(j)
                l = lt[i]
                if l:
                    mask = ltmask[d]
                    for j in l:
                        jd = dom[j]
                        nd = jd & mask
                        if nd != jd:
                            if nd == 0:
                                return False
                            dom[j] = nd
                            dirty |= umask[j]
                            if not inq[j]:
                                inq[j] = 1
                                append(j)
            if not dirty:
                return True
            changed = False
            todo = dirty
            dirty = 0
            while todo:
                lsb = todo & -todo
                todo ^= lsb
                unit = units[lsb.bit_length() - 1]
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full:
                    return False
                hs = once & ~twice
                if hs:
                    for i in unit:
                        d = dom[i]
                        if d & (d - 1) and d & hs:
                            nd = d & hs
                            if nd & (nd - 1):
                                return False
                            dom[i] = nd
                            changed = True
                            dirty |= umask[i]
                            if not inq[i]:
                                inq[i] = 1
                                append(i)
            if not changed and not dirty:
                return True

    def search(dom, stack):
        if not propagate(dom, stack):
            return None
        best = -1
        bestc = 99
        bestd = 0
        for i, d in enumerate(dom):
            if d & (d - 1):
                c = d.bit_count()
                if c < bestc:
                    bestc = c
                    best = i
                    bestd = d
                    if c == 2:
                        break
        if best < 0:
            return dom
        bits = []
        d = bestd
        while d:
            bit = d & -d
            d ^= bit
            bits.append(bit)
        if len(bits) > 2:
            # Rarest value among row/column peers first.
            pr = peers[best]
            scored = []
            for bit in bits:
                s = 0
                for p in pr:
                    if dom[p] & bit:
                        s += 1
                scored.append((s, bit))
            scored.sort()
            bits = [b for _, b in scored]
        for bit in bits:
            nd = dom[:]
            nd[best] = bit
            r = search(nd, [best])
            if r is not None:
                return r
        return None

    return search(dom, seeds)


def run(data):
    a = list(map(int, data.split()))
    if not a:
        return ""
    pos = 1
    out_lines = []
    for _ in range(a[0]):
        n, k = a[pos], a[pos + 1]
        pos += 2
        grid = a[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            ineqs.append((a[pos] * n + a[pos + 1],
                          a[pos + 2] * n + a[pos + 3]))
            pos += 4
        dom = solve(n, grid, ineqs)
        if dom is None:
            # The brief guarantees a unique solution; this fallback only
            # keeps the output shape valid if that ever fails.
            vals = [v if v else 1 for v in grid]
        else:
            vals = [d.bit_length() for d in dom]
        for r in range(n):
            out_lines.append(" ".join(map(str, vals[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    names = []
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        result = run(data)
        os.makedirs("/output", exist_ok=True)
        stem = name.rsplit(".", 1)[0] if "." in name else name
        with open("/output/" + stem + ".out", "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
