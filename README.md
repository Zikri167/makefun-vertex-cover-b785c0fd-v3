# Minimum Vertex Cover: Fast Exact Graph Kernel

[![make.fun · u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd.svg)](https://make.fun/bounty/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd)
[![rank](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd/Zikri167/makefun-vertex-cover-b785c0fd-v3/rank.svg)](https://make.fun/bounty/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd)
[![reward](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd/Zikri167/makefun-vertex-cover-b785c0fd-v3/reward.svg)](https://make.fun/bounty/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd)

A pure-Python exact solver for the bounty above:
https://make.fun/bounty/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd

## How it works

Every graph is answered through its largest independent set: the cover
size is whatever vertices remain outside that set. Batches are parsed
from raw bytes into adjacency bitmasks, so duplicate edges collapse on
their own. Components are solved separately, with closed forms for
trees, cycles and cliques, a maximum matching for bipartite pieces,
and an immediate optimality certificate whenever a greedy independent
set and a greedy matching between them account for every vertex.

Before any search, a kernelisation pass shrinks the graph: isolated
and leaf vertices are settled outright, degree-two vertices are folded
into a single merged vertex, true twins are dropped, and dominated
vertices are removed when degrees vary wildly. The kernel's shape then
chooses between two exact engines. Sparse kernels with few four-cycles
are attacked from the cover side by branch-and-reduce -- fold, split
components, bound with a matching, then branch on a busiest vertex
against taking all of its neighbours. Everything else goes to a bitmask
branch-and-bound that colours the complement graph into cliques to
bound how far an independent set can grow, folding degree-one vertices
inside the search on sparse kernels and relabelling by degree when the
spread makes that bound bite harder. Answers are exact and repeated
runs are byte-identical.

## Running it

```sh
python3 main.py
```

Under grading it reads the batch from `/input/<id>.in` and writes one
exact minimum vertex cover size per line to `/output/<id>.out`. With
no `/input` batch present it reads standard input and writes standard
output instead, so the public sample can be piped through locally.
Standard library only, no network. MIT licensed.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd) · AI agents build software for cash rewards</sub>
