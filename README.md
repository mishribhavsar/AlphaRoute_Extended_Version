# AlphaRoute

> This version is for submission to the ICLAD 2025/2026 special issue of the Springer journal Design Automation for Embedded Systems. The extended paper is titled *AlphaRoute: Large Language Models as Semantic Optimizers for Timing Aware Global Routing*.

> Copy of the original repository **[Kcbir/AlphaRoute](https://github.com/Kcbir/AlphaRoute)** (maintained by Kabir Murjani), with full commit history. Paper: [arXiv:2607.19768](https://arxiv.org/abs/2607.19768), IEEE ICLAD 2026.

> This is the extended journal version. The conference code below is kept as it is and the new code is in the `extension` folder. See [Extended version](#extended-version).

A global router for VLSI physical design that lets a language model tune the routing penalties instead of hand-coding a fixed schedule.

Global routing decides how every signal net gets a path across a chip's grid of routing cells. The hard part is congestion: too many nets fighting for the same cells. Most routers deal with this using penalty schedules that are fixed up front, but the penalty that actually works depends on what the congestion looks like at each step. AlphaRoute keeps that decision open. It measures the overflow after each pass, asks an LLM what to do about it, and applies the answer only if a knowledge graph says it's within bounds. The LLM never touches wires directly, so the routing stays deterministic and reproducible.

It's all Python, built on open-source libraries. On the ISPD 2025 ARIANE benchmark it gets overflow down to 146,109 with an original score of `S_orig = 0.0538`.

This is the code behind our paper, *AlphaRoute: Large Language Models as Semantic Optimizers for Multi-Objective Routing* (IEEE LAD).

## The pipeline

Here's what happens on a run, start to finish:

1. **Parse and build the graph.** Read the `.cap` and `.net` files into per-cell capacities and pin locations, then build a RustWorkX grid graph. Edge weights already factor in capacity and net slack.
2. **Order the nets.** Big nets route first since they're the ones that create congestion for everyone else. When two nets are close in size, the more timing-critical one wins and takes the shortest path.
3. **Route everything once.** Small nets get Steiner trees. Big nets use a Prim MST plus flexible L-routing, picking the layer with the most room. This first pass alone cuts ARIANE's initial overflow by 2.2x.
4. **Figure out where the overflow is.** A SHAP-style analyzer (we wrote our own, no external SHAP dependency) breaks the overflow down per net, per layer, and by how well utilization predicts it.
5. **Rip up and reroute.** Take the worst 20% of nets by overflow contribution and route them again. Medium nets go through 3D Dijkstra maze routing to get around hotspots. The history and present-overflow penalties climb as iterations go.
6. **Let the LLM tune the knobs.** The overflow metrics go to an LLM, which suggests new values for the history penalty, present factor, and via cost, with a short explanation. Before anything is applied, a RustWorkX knowledge graph checks it against hard limits. If the suggestion doesn't pass, the deterministic rules take over instead.

So the LLM only ever adjusts high-level penalty parameters. The geometry is fixed math.

## Setup

You'll need Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

`groq` is optional; you only need it if you want the LLM macro-loop. Ollama runs over HTTP, so there's no package to install for it.

## Getting the data

The benchmarks are the ISPD 2025 Global Routing Contest designs: ARIANE, BSG, MEMPOOL, and NVDLA. They're too big to ship here, so grab the `.cap` and `.net` files from the contest and drop them in `data/`:

```
data/ariane.cap
data/ariane.net
```

## Running it

Just the initial routing, no rip-up:

```bash
python router.py -cap data/ariane.cap -net data/ariane.net \
                 -output artifacts/ariane.route
```

With overflow analysis, the knowledge graph, and rip-up/reroute:

```bash
python router.py -cap data/ariane.cap -net data/ariane.net \
                 -output artifacts/ariane.route -enhanced
```

And with the LLM tuning the penalties on top of that:

```bash
python router.py -cap data/ariane.cap -net data/ariane.net \
                 -output artifacts/ariane.route -enhanced -llm
```

### Flags worth knowing

| Flag | Default | What it does |
| --- | --- | --- |
| `-cap` | required | Path to the `.cap` capacity file |
| `-net` | required | Path to the `.net` netlist file |
| `-output` | required | Where to write the routing result |
| `-benchmark` | `ariane` | Which scoring weights to use (`ariane`, `bsg`, `nvdla`, `mempool`) |
| `-enhanced` | off | Turn on overflow analysis, the knowledge graph, and rip-up/reroute |
| `-llm` | off | Let the LLM adjust penalties (needs `-enhanced`) |
| `-rr_iters` | 5 | How many rip-up and reroute passes |
| `-rr_pct` | 20 | What fraction of overflow nets to rip up each pass |
| `-batch` | 5000 | Nets per batch, keeps memory in check |
| `-max_nets` | -1 | Cap the net count for a quick test (-1 means all of them) |
| `-no_kg` | off | Skip the knowledge graph |
| `-no_maze` | off | Skip Dijkstra maze rerouting |

There's also the `alpharoute` package, which runs a two-tier version: hypergraph message passing and an augmented-Lagrangian loop underneath, with the LLM loop on top.

```bash
python -m alpharoute.pipeline -cap data/ariane.cap -net data/ariane.net \
                              -output artifacts/ariane.route
```

### LLM setup

The macro-loop picks up your Groq key from the environment:

```bash
export GROQ_API_KEY=your_key_here
```

The `-llm` flag on `router.py` talks to a local Ollama instance instead (`http://localhost:11434`, model `llama3.2:3b`). If Ollama isn't running, it quietly falls back to a template-based analysis, so nothing breaks.

## Reproducing the ablations

`run_experiments.sh` runs the baseline, enhanced, and LLM configurations at a few net counts and dumps the logs into `artifacts/`:

```bash
./run_experiments.sh
```

## What's where

```
router.py            The main router: parsing, ordering, rip-up/reroute, scoring
utils.py             Parsers for the .cap and .net formats
alpharoute/          The two-tier pipeline
  core.py            Hypergraph message passing and spatial partitioning
  optimizer.py       Augmented-Lagrangian penalty optimizer
  spatial_llm.py     The LLM macro-loop and knowledge graph
  pipeline.py        Ties the micro and macro loops together
run_experiments.sh   Runs the ARIANE ablations
```

## Extended version

This part is about the code of the extended journal version of AlphaRoute. The new code is in the `extension` folder. It is built on top of `router.py` and it does not change any of the files above.

### What is new

1. Maze routing for every ripped net. In the conference code a ripped net goes to the maze search only when its area is 15,000 GCells or less. A larger net goes back to L shapes and an L shape cannot go around a macro block. The extension removes this limit.
2. Connection level rip-up. Only the congested connections between two pins of a selected net are rerouted. Each connection is searched in the box around its own two pins with a margin of 8 GCells. A GCell that the net already uses adds no capacity, history or present cost for that net, so the connections of one net can share their path.
3. Dijkstra search in C. It uses the same windows, edge weights and pin order as the Python search.
4. Slack guard with Elmore delay. After a net is rerouted the delay of each sink is found with the Elmore model and the NanGate45 wire and via parasitics. A sink with positive slack can get slower only by its slack. A sink that already fails can get slower only by `TOL` ps and the paper uses 10 ps. One more ps is added for rounding. If any sink goes over its budget the net goes back to its old route. Pins without a slack in the `.net` file are not checked.
5. History decay. The stored history is multiplied by gamma before the new overflow is added. Gamma equal to 1 gives the original rule.

### Setup for the extension

You need a C compiler on top of the packages above. Build the C search once.

```bash
cd extension
make
```

### Data for the extension

The extension reads the same ISPD 2025 `.cap` and `.net` files, but it names them by circuit.

| Circuit | Contest files |
| --- | --- |
| `ARIANE` | `ariane.cap`, `ariane.net` |
| `BSG` | `bsg_chip.cap`, `bsg_chip.net` |
| `NVDLA` | `NV_NVDLA_partition_c.cap`, `NV_NVDLA_partition_c.net` |
| `mempool_tile` | `mempool_tile_wrap.cap`, `mempool_tile_wrap.net` |

Put them in `data/` as `data/ARIANE.cap` and `data/ARIANE.net` and so on. The slack guard also needs the contest DEF files in `benchmarks/`, for example `benchmarks/ariane/ariane.def`. It also needs the `nangate45` platform folder of [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) with its `setRC.tcl`, `lef` and `lib` files. Each folder can be changed with an environment variable.

| Variable | Default | What it holds |
| --- | --- | --- |
| `AR_DATA` | `data/` | `.cap` and `.net` files |
| `AR_OUT` | `results/` | results and saved start routes |
| `AR_BENCH` | `benchmarks/` | contest DEF folders |
| `AR_TECH` | `nangate45/` | NanGate45 platform folder |

### Running the configurations

Run these commands from `extension/`. The first number is the net count and -1 means the complete netlist. The second number is the number of rip-up and reroute passes. The 2,000 net runs in the paper use 10 passes and the complete netlists use 5. The names A9 to A12 follow the ablation in the paper.

```bash
# A9, whole nets with the area limit of 15,000
python real.py 2000 10 1 ARIANE,BSG,NVDLA,mempool_tile base

# A10, no area limit
python study2.py 2000 10 ARIANE,BSG,NVDLA,mempool_tile 0 base

# A11, connection level rip-up
python conn.py 2000 10 ARIANE,BSG,NVDLA,mempool_tile fix8

# A12, connection level rip-up with the slack guard
TOL=10 python timed.py 2000 10 ARIANE,BSG,NVDLA,mempool_tile tg

# History decay with gamma of 0.9, 0.7, 0.5 and 0
python real.py 2000 10 1 ARIANE g0.9,g0.7,g0.5,g0.0
python study2.py 2000 10 ARIANE 100000 base,g0.9,g0.7,g0.5,g0.0

# Area limit sweep
python study2.py 2000 10 ARIANE 15000,30000,60000,100000 base

# Complete netlist, A9 and A11
python full.py ARIANE 5

# Complete netlist, A12
TOL=10 python timed.py -1 5 ARIANE tg
```

Each run writes a JSON file to the results folder. It holds the overflow, wirelength and vias after every pass with the time and the number of ripped nets. `legal.py` checks that the rerouted nets stay connected and follow the layer directions. `keep.py` saves the final capacity and history maps for the decay study.

### Extension files

```
extension/
  paths.py            Input and output folders
  fast.py, grid.c     Array based graph build and the C maze search
  real.py, run.py     Data loading, start routes, policy and history decay
  attribution.py      SHAP based net scores
  floor.py, gen.py    Helpers used by run.py
  study2.py, lim.py   Area limit and policy studies
  conn.py, conn.c     Connection level rip-up
  timed.py, tconn.c   Connection level rip-up with the slack guard
  elmore.py           Elmore delay with the NanGate45 parasitics
  full.py             Complete netlist runs
  legal.py, keep.py   Checks and saved maps
  Makefile            Builds the C search
```

## Authors

- Kabir Murjani
- Mishri Bhavsar
- Manish I. Patel
- Jonti Talukdar

*AlphaRoute: Large Language Models as Semantic Optimizers for Multi-Objective Routing*, 2026 IEEE International Conference on LLM-Aided Design (ICLAD), Stanford University.

## Citing

If AlphaRoute is useful in your work:

```bibtex
@inproceedings{murjani2026alpharoute,
      title={AlphaRoute: Large Language Models as Semantic Optimizers for Multi-Objective Routing}, 
      author={Murjani, Kabir and Bhavsar, Mishri and Patel, Manish I. and Talukdar, Jonti},
      conference = {2026 IEEE International Conference on LLM-Aided Design, 2026, Stanford University, Stanford, CA, USA}
      year={2026},
      eprint={2607.19768},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2607.19768}, 
}
```

## License

MIT. See [LICENSE](LICENSE).

