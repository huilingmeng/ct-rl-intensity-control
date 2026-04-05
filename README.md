# Continuous-Time Reinforcement Learning for Event-Driven Intensity Control

Reference code for *Reinforcement Learning for Intensity Control: An Application to Choice-Based Network Revenue Management* (submitted to *Operations Research*). Main application: **choice-based network revenue management**. There is also a **queueing** admission-control example (Appendix F in the paper).

---

## Overview

**Intensity control** means **continuous-time** dynamics on a **discrete state space**; the **continuous-time horizon** is what distinguishes it from a standard discrete-time MDP.

This repo implements **event-driven** RL: **Poisson** arrivals, actions **when customers arrive**, and a **continuous-time RL policy** evaluated **only at those times**. Inventory moves at **state-jump times**, so each path is **piecewise constant** and needs far fewer time points than a fine **uniform $\Delta t$** grid. **Policy evaluation** and **actor–critic** updates use that structure instead of **discretizing the whole horizon up front**.

**What you get:**

- **Code:** Continuous-time **Monte Carlo** / **temporal difference** **policy evaluation**, **policy gradient**, and **actor-critic** for **event-driven intensity control** (integrals between **jump times**).
- **Theory:** Described in the paper (**martingale** view of **policy evaluation** and **policy gradients**).
- **Experiments:** RL vs. **greedy**, **CDLP**, **ADP**, **DP** (where tractable), and **A2C** on a fixed $\Delta t$ grid; biggest edge for **CT** in **bursty** / **non-stationary** arrivals.

---

## Continuous-time RL vs. discretization-based RL

**Discrete-time (DT / discretization-based) RL — naive procedure**

- Fix a **uniform and pre-specified** $\Delta t$, approximate continuous-time dynamics on that grid (e.g. Bernoulli arrivals ≈ Poisson), then run **standard RL for MDPs** (**A2C**) **at every time step**.
- The policy lives on the grid: a **sub-optimal approximation restricted to the discretization grid** vs. the **true continuous-time optimal policy**.

**Performance–efficiency trade-off (inherent to DT)**

- **Fine $\Delta t$:** better fidelity, but **inflated** MDP horizon → higher **computational cost**, **numerical instabilities** possible.
- **Coarse $\Delta t$:** cheaper, but biased dynamics → usually **hurts performance**.
- **No guideline** for $\Delta t$; trade-off **cannot be evaluated beforehand**; RL can be **very sensitive** to the grid.

**Continuous-time (CT) RL — contrast**

- Simulates **arrivals** and **state-jump times**; **continuous-time policy** queried **only at those times**; **policy evaluation** and **policy gradient** in continuous time.
- **Jump times** are typically **far sparser** than a **refined** uniform grid → avoids an **inflated** discrete horizon for comparable fidelity.
- **`Experiment_Four` (§6.5), bursty arrivals:** CT beats **A2C** at several $\Delta t$ choices with run cost similar to **coarse** DT; **finer $\Delta t$** helps DT’s return but costs much more wall time—classic **performance–efficiency trade-off** for grid-based RL.

---

## Key concepts (quick reference)

- **Event-driven:** **Poisson** arrivals; actions **at arrivals**; no requirement to **discretize the time horizon upfront**.
- **Jump times:** State is **piecewise constant** between **state-jump times**; policies can be run **by querying only at arrival times**—usually many fewer points than a **naive** uniform grid.
- **Integrals:** Time integrals in **policy evaluation** / **gradients** are taken between **jump times**, which avoids most of the error and cost of forcing everything through a fixed $\Delta t$ MDP.
- **Baselines in code:** **Greedy**, **CDLP**, **ADP**, refined **DP** (small instances), and **A2C** with **different discretization levels**; **bursty** tests highlight CT vs. DT.

---

## Repository Structure

Layout mirrors **§6** (and **Appendix F**) of the paper. Each experiment folder is **self-contained**: RL by **function-approximation** subfolder; **benchmarks** are separate scripts.

```
├── requirements.txt
├── Experiment_One/          # Paper §6.2 — small network
│   ├── Linear-Pair/
│   └── Benchmarks/
├── Experiment_Two/          # Paper §6.3 — medium airline network
│   ├── Linear-Pair/
│   ├── Linear-RO/
│   ├── 2-NNs/
│   └── Benchmarks/
├── Experiment_Three/        # Paper §6.4 — large-scale network
│   ├── 2-NNs/
│   └── Benchmarks/
├── Experiment_Four/         # Paper §6.5 — continuous-time vs. discrete-time RL
│   ├── CT_Linear-Pair/
│   ├── CT_Linear-RO/
│   ├── CT_2-NNs/
│   ├── DT-0.5_Linear-Pair/
│   ├── DT-0.5_Linear-RO/
│   ├── DT-0.5_2-NNs/
│   ├── DT-0.05_Linear-Pair/
│   ├── DT-0.05_Linear-RO/
│   └── DT-0.05_2-NNs/
└── Experiment_for_Queueing_Control/   # Paper Appendix F — queueing admission control
    ├── 2-NNs/
    └── Benchmarks/
```

**Note.** Runs may create local **`wandb/`** directories (Weights & Biases logging) inside method folders; these are run artifacts, not part of the core source layout.

---

## Quick Start

From the **repository root**, install dependencies, then `cd` into a method folder and run **`main.py`**. RL scripts log to **Weights & Biases** by default; run `wandb login` once, or set `WANDB_MODE=offline` to skip the cloud UI.

```bash
pip install -r requirements.txt
```

**One minimal entry point per experiment** (§6.2–§6.5 and Appendix F in the article):

```bash
# Experiment One — §6.2 small network (continuous-time actor–critic, Linear-Pair)
cd Experiment_One/Linear-Pair
python main.py
```

```bash
# Experiment Two — §6.3 medium airline network (Linear-Pair)
cd Experiment_Two/Linear-Pair
python main.py
```

```bash
# Experiment Three — §6.4 large-scale 2-NNs actor–critic
# Requires the five .pt instance files in Experiment_Three/ (see “Notes on .pt files” below).
cd Experiment_Three/2-NNs
python main.py
```

```bash
# Experiment Four — §6.5 bursty arrivals, continuous-time RL (Linear-Pair)
cd Experiment_Four/CT_Linear-Pair
python main.py
```

```bash
# Experiment Four — same instance, discrete-time A2C with coarse grid (∆t = 0.5), for contrast
cd Experiment_Four/DT-0.5_Linear-Pair
python main.py
```

```bash
# Queueing control — Appendix F (neural actor–critic)
cd Experiment_for_Queueing_Control/2-NNs
python main.py
```

**Fast benchmark check (no training loop).** From `Experiment_One/Benchmarks`, `python Greedy.py` runs a short simulation for the §6.2 instance (no Gurobi). LP-based scripts (`CDLP.py`, `ADP.py`, …) need a **Gurobi** license.

For more folders (Linear-RO, 2-NNs, other $\Delta t$ in Experiment Four), use the same pattern: `cd <folder>` then `python main.py`. Full options are summarized in **How to Run** below.

---

## Mapping to the paper

Folders ↔ sections of the companion article (sizes and roles match the code and comments).

| Folder | Section | What it is |
|--------------------|-----------------|------|
| `Experiment_One` | §6.2 | Small network (2 resources, 3 products); Linear-Pair continuous-time actor–critic; benchmarks include discretized DP and ADP. |
| `Experiment_Two` | §6.3 | Medium airline network (6 legs, 9 products, three segments); compares Linear-Pair, Linear-RO, and 2-NNs RL; benchmarks include CDLP, ADP (multiple $\Delta t$), and interpolation-style ADP diagnostics. |
| `Experiment_Three` | §6.4 | Large-scale instance ($m=100$ resources, $n=200$ products); neural actor–critic only; benchmarks CDLP, Greedy, Uniform-Random. Instance tensors are loaded from `.pt` files (see below). |
| `Experiment_Four` | §6.5 | **Continuous-time vs. discrete-time RL** in a **bursty arrival environment** (piecewise arrival rate with a surge interval). **CT_*** = continuous-time, event-driven actor–critic; **DT-$\Delta t$_*** = **discrete-time A2C** with $\Delta t\in\{0.5,0.05\}$ (**different discretization levels**). |
| `Experiment_for_Queueing_Control` | Appendix F | Single-server admission control; neural actor–critic vs. DP and heuristic benchmarks. |

---

## Function approximation schemes

Three **critic / actor** designs from §6—each is its own subfolder with `model.py` and `data.py`.

- **Linear-Pair** — **Linear** value function: **time** enters as polynomials in **$(1-t/T)$**, **inventory** linearly (same spirit as common **ADP** shapes, but in continuous time). **Softmax** policy over assortments with **pairwise** product scores so parameter count scales as **$O(n^2)$** instead of **$O(2^n)$**.
- **Linear-RO** — Same **linear** value side as Linear-Pair. Policy only randomizes over **revenue-ordered** assortments per customer segment, then **intersects** with what is **in stock** at the current state (structured **softmax**).
- **2-NNs** — **Fully connected ReLU** **critic** and **actor** on **(time, state)**. The actor outputs **per-product** probabilities (**sigmoid** / **Bernoulli** draws) instead of one logit per full subset, which keeps large $n$ runs tractable.

Use **2-NNs** for the **largest** network in this repo; linear variants are for smaller §6.2–§6.3-style instances.

---

## Benchmarks

`Benchmarks/` runs **non-RL** policies alongside the learned ones:

- **Greedy**, **CDLP**, **ADP**, **DP** on a fine time grid (where the state space is small enough), plus **uniform random** where provided.
- `Experiment_Two/Benchmarks` also has **interpolation-style** ADP checks.

**Gurobi** is required for **CDLP** and **ADP** (see `gurobipy` in `requirements.txt`).

---

## How to Run

### Environment

- **Python**: 3.8.20 is recommended. 
- **PyTorch**: CUDA optional; scripts use `cuda` when available.
- **Gurobi**: 10.0.2 is used; a valid license required for CDLP/ADP benchmarks.
- **Weights & Biases**: `wandb.init(...)` appears in RL `main.py` files; configure `wandb login` or adjust/remove logging for offline use.

Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

### Reinforcement learning (actor–critic)

From the relevant method directory, run:

```bash
cd Experiment_One/Linear-Pair
python main.py
```

Use the same pattern for other RL folders, for example:

```bash
cd Experiment_Two/Linear-RO && python main.py
cd Experiment_Four/CT_2-NNs && python main.py
cd Experiment_for_Queueing_Control/2-NNs && python main.py
```

`Experiment_Four` contains **nine** separate projects; run each `main.py` in isolation for the CT vs. DT comparison.

### Benchmarks

From the appropriate `Benchmarks` folder:

```bash
cd Experiment_One/Benchmarks
python DP.py
python ADP.py
python CDLP.py
python Greedy.py
python Uniform-Random.py
```

`Experiment_Two/Benchmarks` adds `ADP_solution_comparision.py` for ADP / diagnostic runs. `Experiment_Three/Benchmarks` and `Experiment_for_Queueing_Control/Benchmarks` follow the same “`python <script>.py`” pattern; see each file’s header for instance parameters.

---

## Notes on `.pt` Files (Experiment Three)

`Experiment_Three/2-NNs/main.py` and the scripts in `Experiment_Three/Benchmarks/` automatically **load** the following tensors from the **parent** directory `Experiment_Three/`:

- `extended_consumption_matrix.pt`
- `extended_product_fare.pt`
- `segment_indicator.pt`
- `true_segment_weights.pt`
- `true_MNL_weights.pt`

These files provide the **large randomized instance** (consumption matrix, prices, segment structure, and MNL weights) as described in §6.4. The presence of these data files ensures full reproducibility for all large-scale experiments in this section; no additional setup is required.


---

## Reproducibility Notes

- **Hardware.** Reported timings used Linux, multiple CPUs, **NVIDIA A100** GPUs. Smaller machines work but run longer; the large-scale RL experiment is inherently costly.
- **Randomness.** Training uses stochastic simulation and (where applicable) neural optimization; **fixed seeds** are not uniformly enforced across all entry points—repeat runs may differ in detail while preserving qualitative conclusions.
- **Software versions (important).** The ADP/CDLP benchmark results are sensitive to the software and system environment, including Python version, Gurobi version, and operating system, due to differences in numerical tolerances and solver behavior.  The original experiments were conducted with **Python 3.8.20**, **Gurobi 10.0.2** on a Linux 64-bit operating system. For closest replication of the reported results, we recommend matching these settings.
- **Logging.** Disabling or swapping `wandb` does not change the optimization logic but removes experiment tracking.

---