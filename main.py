"""Exact minimum vertex cover sizes for a batch of small graphs.

The answer for a graph is its vertex count minus the size of a largest
independent set, so the solver below hunts for that set.  Adjacency is
kept in integer bitmasks throughout.  Connected components are handled
one at a time; trees, cycles and cliques have closed forms, bipartite
components are settled by a maximum matching, and a greedy independent
set that meets a greedy matching certifies optimality on the spot.

What is left is kernelised first: isolated and leaf vertices are taken
outright, degree-two vertices are folded into a single merged vertex,
true twins are dropped, and -- when degrees vary wildly -- dominated
vertices are removed.  The kernel's shape then picks the exact engine:
sparse kernels with few four-cycles go to a branch-and-reduce search
on the cover side (branch on a vertex or on all of its neighbours,
with folding and a matching bound), while the rest go to a bitmask
branch-and-bound that colours the complement graph into cliques to
bound how far an independent set can still grow, optionally folding
degree-one vertices inside the search and relabelling by degree when
that makes the colouring bite.  Everything is deterministic and uses
only the standard library.
"""

import os
import sys

sys.setrecursionlimit(10000)
_BIT = [1 << i for i in range(64)]
_ANS = [str(i).encode() for i in range(65)]
_SEPARATORS = bytes.maketrans(b" \n\r\t", b",,,,")


def _verts(mask):
    out = []
    while mask:
        lsb = mask & -mask
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


def _tree_alpha(adj, verts):
    root = verts[0]
    size = max(verts) + 1
    parent = [-2] * size
    parent[root] = -1
    order = [root]
    for v in order:
        nb = adj[v]
        while nb:
            lsb = nb & -nb
            u = lsb.bit_length() - 1
            nb ^= lsb
            if parent[u] == -2:
                parent[u] = v
                order.append(u)
    take = [1] * size
    skip = [0] * size
    for v in reversed(order):
        p = parent[v]
        if p >= 0:
            take[p] += skip[v]
            skip[p] += take[v] if take[v] > skip[v] else skip[v]
    return take[root] if take[root] > skip[root] else skip[root]


def _triangle_sample(adj, verts, mask):
    """True if a triangle is found around a sampled vertex."""
    v = verts[len(verts) // 2]
    nb = adj[v] & mask
    scan = nb
    while scan:
        lsb = scan & -scan
        u = lsb.bit_length() - 1
        scan ^= lsb
        if adj[u] & nb:
            return True
    return False


def _bipartite_alpha(adj, verts, mask, edges=0):
    colour = [0, 0]
    seen = 0
    for start in verts:
        if seen & _BIT[start]:
            continue
        frontier = _BIT[start]
        seen |= frontier
        side = 0
        while frontier:
            colour[side] |= frontier
            reached = 0
            scan = frontier
            while scan:
                lsb = scan & -scan
                reached |= adj[lsb.bit_length() - 1]
                scan ^= lsb
            if reached & colour[side]:
                return None
            frontier = reached & mask & ~seen
            seen |= frontier
            side ^= 1
    left = [v for v in verts if colour[0] & _BIT[v]]
    right_mask = colour[1]
    if edges > 140:
        match_of_right = {}
        seen_stamp = [0] * (max(verts) + 1)
        stamp = [0]

        def augment_mask(v):
            partners = adj[v] & right_mask
            while partners:
                u = partners.bit_length() - 1
                partners ^= _BIT[u]
                if seen_stamp[u] == stamp[0]:
                    continue
                seen_stamp[u] = stamp[0]
                owner = match_of_right.get(u)
                if owner is None or augment_mask(owner):
                    match_of_right[u] = v
                    return True
            return False

        matching = 0
        for v in sorted(left, key=lambda x: adj[x].bit_count()):
            stamp[0] += 1
            if augment_mask(v):
                matching += 1
        return len(verts) - matching
    neighbours = {v: _verts(adj[v] & right_mask) for v in left}
    match_of_right = {}
    seen_stamp = [0] * (max(verts) + 1)
    stamp = [0]

    def augment(v):
        for u in neighbours[v]:
            if seen_stamp[u] == stamp[0]:
                continue
            seen_stamp[u] = stamp[0]
            owner = match_of_right.get(u)
            if owner is None or augment(owner):
                match_of_right[u] = v
                return True
        return False

    matching = 0
    for v in sorted(left, key=lambda x: len(neighbours[x])):
        stamp[0] += 1
        if augment(v):
            matching += 1
    return len(verts) - matching


def _kernelise(adj, verts, mask, degrees, allow_domination):
    """Low-degree reductions, true twins, and gated domination.

    Returns (rows, mask, offset): alpha of the original component is
    offset plus alpha of the kernel described by rows/mask.  The
    degrees list is parallel to verts.
    """
    rows = list(adj)
    offset = 0
    deg = [0] * len(rows)
    for v, d in zip(verts, degrees):
        deg[v] = d
    queue = [v for v in verts if deg[v] <= 2]
    in_queue = [False] * len(rows)
    for v in queue:
        in_queue[v] = True

    def drop(removed):
        nonlocal mask
        mask &= ~removed
        scan = removed
        while scan:
            lsb = scan & -scan
            x = lsb.bit_length() - 1
            scan ^= lsb
            nb = rows[x] & mask
            while nb:
                l2 = nb & -nb
                y = l2.bit_length() - 1
                nb ^= l2
                deg[y] -= 1
                if deg[y] <= 2 and not in_queue[y]:
                    in_queue[y] = True
                    queue.append(y)

    twins_done = False
    domination_done = not allow_domination
    while True:
        while queue:
            v = queue.pop()
            in_queue[v] = False
            if not mask >> v & 1 or deg[v] > 2:
                continue
            nb = rows[v] & mask
            d = nb.bit_count()
            deg[v] = d
            if d == 0:
                offset += 1
                drop(_BIT[v])
            elif d == 1:
                offset += 1
                drop(_BIT[v] | nb)
            else:
                a = (nb & -nb).bit_length() - 1
                b = (nb ^ _BIT[a]).bit_length() - 1
                offset += 1
                if rows[a] >> b & 1:
                    # v sits in a triangle: one of the three is taken.
                    drop(_BIT[v] | _BIT[a] | _BIT[b])
                else:
                    # Fold v, a, b into one merged vertex reusing v.
                    merged = (rows[a] | rows[b]) & mask & ~(
                        _BIT[v] | _BIT[a] | _BIT[b])
                    scan = merged
                    while scan:
                        lsb = scan & -scan
                        x = lsb.bit_length() - 1
                        scan ^= lsb
                        deg[x] += 1 - ((rows[a] >> x & 1)
                                       + (rows[b] >> x & 1))
                        rows[x] = (rows[x] & ~(_BIT[a] | _BIT[b])) | _BIT[v]
                        if deg[x] <= 2 and not in_queue[x]:
                            in_queue[x] = True
                            queue.append(x)
                    rows[v] = merged
                    deg[v] = merged.bit_count()
                    mask &= ~(_BIT[a] | _BIT[b])
                    if deg[v] <= 2 and not in_queue[v]:
                        in_queue[v] = True
                        queue.append(v)
        if not mask:
            break
        if not twins_done:
            twins_done = True
            seen_closed = set()
            extras = 0
            for v in _verts(mask):
                key = (rows[v] & mask) | _BIT[v]
                if key in seen_closed:
                    extras |= _BIT[v]
                else:
                    seen_closed.add(key)
            if extras:
                drop(extras)
                continue
        if not domination_done:
            domination_done = True
            verts_now = _verts(mask)
            if len(verts_now) >= 16:
                pairs = sorted(
                    ((rows[v] & mask) | _BIT[v], v) for v in verts_now)
                removed = 0
                for cv, v in reversed(pairs):
                    cv_size = cv.bit_count()
                    for cu, u in pairs:
                        if cu.bit_count() >= cv_size:
                            break
                        if not removed & _BIT[u] and cu & ~cv == 0:
                            # N[u] inside N[v]: some optimum avoids v.
                            removed |= _BIT[v]
                            break
                if removed:
                    drop(removed)
                    continue
        break
    return rows, mask, offset


def _c4_sample(adj, verts, mask, limit):
    """Sampled count of pairs sharing two neighbours (early exit)."""
    step = max(1, len(verts) // 16)
    total = 0
    for v in verts[::step]:
        seen1 = 0
        seen2 = 0
        nb = adj[v] & mask
        while nb:
            lsb = nb & -nb
            w = lsb.bit_length() - 1
            nb ^= lsb
            row = adj[w] & mask
            seen2 |= seen1 & row
            seen1 |= row
        total += (seen2 & ~_BIT[v]).bit_count()
        if total > limit:
            return total
    return total


def _vc_tau(adj, mask, upper):
    """Exact cover size of a sparse kernel by branch-and-reduce.

    upper is the size of a cover already in hand; the search only has
    to beat it or confirm it.  Reductions fold degree-two vertices,
    take leaves' neighbours, split components, and bound with a greedy
    matching before branching on a busiest vertex.
    """
    def rec(rows, alive, cost, cap):
        rows = list(rows)
        while True:
            if cost >= cap:
                return cap
            if not alive:
                return cost
            scan = alive
            action = None
            degrees = {}
            while scan:
                lsb = scan & -scan
                v = lsb.bit_length() - 1
                scan ^= lsb
                d = (rows[v] & alive).bit_count()
                degrees[v] = d
                if d <= 2 and action is None:
                    action = (v, d)
            if action is None:
                break
            v, d = action
            if d == 0:
                alive &= ~_BIT[v]
                continue
            nb = rows[v] & alive
            if d == 1:
                cost += 1
                alive &= ~(_BIT[v] | nb)
                continue
            a = (nb & -nb).bit_length() - 1
            b = (nb ^ _BIT[a]).bit_length() - 1
            cost += 1
            if rows[a] >> b & 1:
                cost += 1
                alive &= ~(_BIT[v] | _BIT[a] | _BIT[b])
            else:
                merged = (rows[a] | rows[b]) & alive & ~(
                    _BIT[v] | _BIT[a] | _BIT[b])
                scan = merged
                while scan:
                    lsb = scan & -scan
                    x = lsb.bit_length() - 1
                    scan ^= lsb
                    rows[x] = (rows[x] & ~(_BIT[a] | _BIT[b])) | _BIT[v]
                rows[v] = merged
                alive &= ~(_BIT[a] | _BIT[b])
        seed = alive & -alive
        comp = seed
        frontier = seed
        while frontier:
            reached = 0
            scan = frontier
            while scan:
                lsb = scan & -scan
                reached |= rows[lsb.bit_length() - 1]
                scan ^= lsb
            frontier = reached & alive & ~comp
            comp |= frontier
        if comp != alive:
            mid = rec(rows, comp, cost, cap)
            if mid >= cap:
                return cap
            return rec(rows, alive & ~comp, mid, cap)
        used = 0
        matching = 0
        scan = alive
        while scan:
            lsb = scan & -scan
            v = lsb.bit_length() - 1
            scan ^= lsb
            if used & lsb:
                continue
            partners = rows[v] & alive & ~used & ~lsb
            if partners:
                used |= lsb | (partners & -partners)
                matching += 1
        if cost + matching >= cap:
            return cap
        v = max(degrees, key=degrees.get)
        best = rec(rows, alive & ~_BIT[v], cost + 1, cap)
        nb = rows[v] & alive
        if cost + degrees[v] < best:
            other = rec(rows, alive & ~(_BIT[v] | nb),
                        cost + degrees[v], best)
            if other < best:
                best = other
        return best

    result = rec(adj, mask, 0, upper)
    return result if result < upper else upper


def _bbmc_alpha(adj, verts, mask, lower, strip):
    """Exact alpha by branch-and-bound over complement colourings.

    Colouring the complement partitions candidates into cliques of the
    original graph, so the colour count bounds any independent set
    among them.  With strip set, degree-one candidates are folded
    into the set before colouring, which is always safe.
    """
    complement = [0] * (max(verts) + 1)
    for v in verts:
        complement[v] = mask & ~adj[v] & ~_BIT[v]
    best = [lower]

    def expand(depth, cand):
        if strip:
            while cand:
                scan = cand
                acted = False
                while scan:
                    v = scan.bit_length() - 1
                    bit = _BIT[v]
                    scan ^= bit
                    nb = adj[v] & cand
                    if nb == 0:
                        depth += 1
                        cand ^= bit
                        acted = True
                        break
                    if nb & (nb - 1) == 0:
                        depth += 1
                        cand &= ~(bit | nb)
                        acted = True
                        break
                if not acted:
                    break
            if not cand:
                if depth > best[0]:
                    best[0] = depth
                return
            if depth + cand.bit_count() <= best[0]:
                return
        order = []
        starts = []
        uncoloured = cand
        count = 0
        while uncoloured:
            starts.append(count)
            pool = uncoloured
            while pool:
                v = pool.bit_length() - 1
                bit = _BIT[v]
                order.append(v)
                count += 1
                uncoloured &= ~bit
                pool &= ~(bit | complement[v])
        starts.append(count)
        limit = best[0] - depth
        for c in range(len(starts) - 1, 0, -1):
            if c <= limit:
                return
            for i in range(starts[c] - 1, starts[c - 1] - 1, -1):
                v = order[i]
                rest = cand & complement[v]
                if rest:
                    expand(depth + 1, rest)
                    limit = best[0] - depth
                elif depth + 1 > best[0]:
                    best[0] = depth + 1
                    limit = best[0] - depth
                cand &= ~_BIT[v]

    expand(0, mask)
    return best[0]


def _relabel(adj, verts, degrees, mask):
    """Relabel so low-degree vertices carry the highest labels.

    The colouring search works from the highest label down, so this
    ordering makes its bound much tighter when degrees vary widely.
    """
    order = [v for _, v in sorted(zip(degrees, verts), reverse=True)]
    position = [0] * (max(verts) + 1)
    for i, v in enumerate(order):
        position[v] = i
    rows = [0] * len(verts)
    for v in verts:
        row = 0
        nb = adj[v] & mask
        while nb:
            lsb = nb & -nb
            u = lsb.bit_length() - 1
            nb ^= lsb
            row |= _BIT[position[u]]
        rows[position[v]] = row
    return rows


def _component_alpha(adj, verts, mask):
    if len(verts) != len(adj):
        masked = [0] * len(adj)
        for v in verts:
            masked[v] = adj[v] & mask
        adj = masked
    offset = 0
    kernelised = False
    while True:
        k = len(verts)
        if k == 1:
            return offset + 1
        if k == len(adj):
            degrees = list(map(int.bit_count, adj))
        else:
            degrees = [(adj[v] & mask).bit_count() for v in verts]
        degree_sum = sum(degrees)
        lo_degree = min(degrees)
        hi_degree = max(degrees)
        edges = degree_sum // 2
        if edges == k - 1:
            return offset + _tree_alpha(adj, verts)
        if edges == k and hi_degree <= 2:
            return offset + k // 2
        if edges == k * (k - 1) // 2:
            return offset + 1
        if lo_degree == hi_degree:
            order = verts
        else:
            order = [v for _, v in sorted(zip(degrees, verts))]
        taken = 0
        greedy = 0
        for v in order:
            if not adj[v] & taken:
                taken |= _BIT[v]
                greedy += 1
        if greedy * 2 >= k:
            used = 0
            matching = 0
            for v in order:
                bit = _BIT[v]
                if used & bit:
                    continue
                partners = adj[v] & mask & ~used & ~bit
                if partners:
                    used |= bit | (partners & -partners)
                    matching += 1
            if greedy + matching == k:
                return offset + greedy
        if edges <= 340 and degree_sum <= 12 * k and (
                degree_sum <= 7 * k or hi_degree - lo_degree >= 3) and (
                2 * degree_sum <= 7 * k
                or not _triangle_sample(adj, verts, mask)):
            bipartite = _bipartite_alpha(adj, verts, mask, edges)
            if bipartite is not None:
                return offset + bipartite
        if not kernelised:
            kernelised = True
            spread = hi_degree - lo_degree
            allow_dom = spread >= 10 and degree_sum <= 7 * k
            low_count = (sum(1 for d in degrees if d <= 2)
                         if lo_degree <= 2 else 0)
            if not allow_dom and not (
                    low_count >= 3
                    or (low_count >= 1 and degree_sum <= 9 * k)
                    or (degree_sum <= 6 * k and len(set(degrees)) <= 4)):
                rows, kernel_mask, kernel_offset = adj, mask, 0
            else:
                rows, kernel_mask, kernel_offset = _kernelise(
                    adj, verts, mask, degrees, allow_dom)
            if not kernel_mask:
                return offset + kernel_offset
            if kernel_mask != mask:
                total = offset + kernel_offset
                unseen = kernel_mask
                while unseen:
                    seed = unseen & -unseen
                    comp = seed
                    frontier = seed
                    while frontier:
                        reached = 0
                        scan = frontier
                        while scan:
                            lsb = scan & -scan
                            reached |= rows[lsb.bit_length() - 1]
                            scan ^= lsb
                        frontier = reached & unseen & ~comp
                        comp |= frontier
                    unseen &= ~comp
                    if comp == kernel_mask:
                        # One kernel component: keep solving it here.
                        adj, verts, mask = rows, _verts(comp), comp
                        offset = total
                        break
                    total += _component_alpha(rows, _verts(comp), comp)
                else:
                    return total
                continue
        # Pick the exact engine from the kernel's shape.
        avg_degree = degree_sum / k
        spread = hi_degree - lo_degree
        strip = avg_degree <= 6.0 and spread >= 4 and k >= 18
        if avg_degree <= 4.6 and k >= 18:
            if avg_degree <= 3.4:
                if _c4_sample(adj, verts, mask, 8) <= 8:
                    return offset + k - _vc_tau(adj, mask, k - greedy)
                strip = True
            elif avg_degree <= 3.6:
                strip = True
            else:
                strip = _c4_sample(adj, verts, mask, 28) >= 28
        if 4 <= spread <= 16 and avg_degree <= 11.0 and k >= 28:
            rows2 = _relabel(adj, verts, degrees, mask)
            verts2 = list(range(k))
            degrees2 = [rows2[v].bit_count() for v in verts2]
            taken = 0
            lower = 0
            for _, v in sorted(zip(degrees2, verts2)):
                if not rows2[v] & taken:
                    taken |= _BIT[v]
                    lower += 1
            return offset + _bbmc_alpha(
                rows2, verts2, (1 << k) - 1, lower, strip)
        return offset + _bbmc_alpha(adj, verts, mask, greedy, strip)


def _graph_alpha(adj, n):
    if n == 0:
        return 0
    degree_sum = sum(map(int.bit_count, adj))
    if degree_sum >= 32 * n:
        return _component_alpha(adj, list(range(n)), (1 << n) - 1)
    unseen = (1 << n) - 1
    total = 0
    while unseen:
        seed = unseen & -unseen
        comp = seed
        frontier = seed
        while frontier:
            reached = 0
            scan = frontier
            while scan:
                lsb = scan & -scan
                reached |= adj[lsb.bit_length() - 1]
                scan ^= lsb
            frontier = reached & unseen & ~comp
            comp |= frontier
        unseen &= ~comp
        if comp == (1 << n) - 1:
            return _component_alpha(adj, list(range(n)), comp)
        k = comp.bit_count()
        if k == 1:
            total += 1
            continue
        if k <= 12:
            verts = []
            degree_sum = 0
            max_degree = 0
            scan = comp
            while scan:
                lsb = scan & -scan
                v = lsb.bit_length() - 1
                scan ^= lsb
                verts.append(v)
                d = (adj[v] & comp).bit_count()
                degree_sum += d
                if d > max_degree:
                    max_degree = d
            edges = degree_sum // 2
            if edges == k - 1:
                total += _tree_alpha(adj, verts)
                continue
            if edges == k and max_degree <= 2:
                total += k // 2
                continue
            if edges == k * (k - 1) // 2:
                total += 1
                continue
            total += _component_alpha(adj, verts, comp)
            continue
        total += _component_alpha(adj, _verts(comp), comp)
    return total


def solve_bytes(data):
    if not data:
        return b""
    numbers = None
    if len(data) > 400000:
        # Very large batches only: the JSON reader parses the strict
        # decimal format faster than split-and-convert, enough to pay
        # for its import.  Any surprise falls back to the plain path.
        try:
            from json import loads
            numbers = loads(
                b"[" + data.translate(_SEPARATORS).rstrip(b",") + b"]")
        except Exception:
            numbers = None
    if numbers is None:
        numbers = list(map(int, data.split()))
    if not numbers:
        return b""
    answers = []
    index = 1
    for _ in range(numbers[0]):
        n = numbers[index]
        m = numbers[index + 1]
        index += 2
        adj = [0] * n
        segment = numbers[index:index + 2 * m]
        index += 2 * m
        for u, v in zip(segment[0::2], segment[1::2]):
            adj[u] |= _BIT[v]
            adj[v] |= _BIT[u]
        answers.append(_ANS[n - _graph_alpha(adj, n)])
    return b"\n".join(answers) + b"\n"


def main():
    names = []
    if os.path.isdir("/input"):
        names = [name for name in os.listdir("/input")
                 if name.endswith(".in")]
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open("/input/" + name, "rb") as handle:
                result = solve_bytes(handle.read())
            with open("/output/" + name[:-3] + ".out", "wb") as handle:
                handle.write(result)
    else:
        data = sys.stdin.buffer.read()
        if data:
            sys.stdout.buffer.write(solve_bytes(data))


if __name__ == "__main__":
    main()
