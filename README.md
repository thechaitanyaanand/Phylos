# PHYLOS — Phylogenetic Hierarchical Yielding Lifelong Ontogenetic System

PHYLOS is a biologically inspired neural control and representation architecture. Unlike standard deep learning architectures that rely on global backpropagation through time, PHYLOS combines **evolutionary optimization (phylogeny)** of hyperparameter structures with **developmental and lifelong local learning (ontogeny)**.

---

## 🧠 Core Architecture

PHYLOS implements six modules mimicking key regions of the mammalian brain, communicating through a dynamic thalamus-like neural router:

1.  **Sensory Cortex Hierarchy (V1 $\rightarrow$ V2 $\rightarrow$ IT):** Low- to high-level feature extraction using localized predictive coding (minimizing variational free energy) and Leaky-GELU activations.
2.  **Prefrontal Cortex (PFC):** Dynamic planning and working memory slot attention for delayed-reward reasoning.
3.  **Hippocampus (DG $\rightarrow$ CA3 $\rightarrow$ CA1):** Rapid episodic memory storage, using homeostatic $K$-Winners-Take-All (kWTA) in the Dentate Gyrus for pattern separation and a continuous Modern Hopfield Network (MHN) in CA3 for autoassociative retrieval.
4.  **Limbic System:** Hypothalamic homeostatic drive-reduction (hunger, energy) and amygdalar valuation tracking to dynamically modulate routing and attention.
5.  **Cerebellum:** Fast motor prediction, timing, and error-correction loops using climbing fibers.
6.  **Basal Ganglia:** Striatal action selection ("Go" / "No-Go") using temporal difference reinforcement learning.

```
                   Sensory Inputs (Grid World)
                               │
                               v
                     [ Sensory Cortex Stack ]
                               │
                               v
      ┌───────────────── [ Thalamus Router ] ─────────────────┐
      │             (Sinkhorn-Knopp Balanced Routing)         │
      │                                                       │
      v                       v                       v       v
[ Limbic Drives ]     [ Hippocampus ]          [ Cerebellum ] │
 (Hunger/Energy)       (Modern Hopfield CA3)   (Timing/Error) │
      │                       │                       │       │
      └───────────────────────┼───────────────────────┘       │
                              v                               v
                    [ Prefrontal Cortex ] ──────────> [ Basal Ganglia ]
                     (WM / Future Planning)            (Action Selection)
                                                              │
                                                              v
                                                       Action Output
```

---

## 🔬 Core Learning Mechanisms

*   **No Global Backpropagation:** Synapses update online using Hebbian plastic updates, Oja's PCA normalization, and predictive coding local gradients.
*   **Predictive Coding Relaxation:** Internal latent states are dynamically optimized at inference time to minimize top-down prediction errors, ensuring robustness to out-of-distribution (OOD) data.
*   **Balanced Dynamic Routing:** The Thalamus routes signals by solving an optimal transport task using the Sinkhorn-Knopp algorithm, avoiding winner-take-all routing collapse.
*   **Functional EWC:** Mutated agents are regularized in behavioral/function space, ensuring structural mutations don't invalidate coordinate-based parameter constraints.
*   **Dynamic Synaptic Growth:** Integrates RigL (Dynamic Sparse Training) to continuously prune low-saliency connections and regrow synapses in high-gradient coordinates.

---

## 📂 Project Structure

```
phylos/
│
├── core/                  # Core orchestrator and routing
│   ├── brain.py           # PhylosBrain central orchestrator
│   ├── router.py          # NeuralRouter (Thalamus) Sinkhorn routing
│   ├── genome.py          # PhylosGenome hyperparameter structure
│   └── development.py     # DevelopmentalController timeline govern
│
├── modules/               # Brain region modules
│   ├── base.py            # Base BrainModule interfaces
│   ├── sensory_cortex.py  # [Phase 2] Hierarchical vision (V1->V2->IT)
│   ├── prefrontal.py      # [Phase 2] Working memory and planning
│   ├── hippocampus.py     # [Phase 2] Modern Hopfield autoassociative
│   ├── limbic.py          # [Phase 2] Homeostatic drive reductions
│   ├── cerebellum.py      # [Phase 2] Motion prediction error correction
│   ├── basal_ganglia.py   # [Phase 2] Striatal action gating
│   └── social_valence.py  # [Phase 2] Embodied feedback module
│
├── mechanisms/            # Plasticity & mathematical primitives
│   ├── predictive_coding.py  # [Phase 3] Variational FEP loops
│   ├── sparse_activation.py  # [Phase 3] kWTA and lateral inhibition
│   ├── hebbian.py            # [Phase 3] Kolen-Pollack and Hebb updates
│   ├── ewc.py                # [Phase 3] Functional EWC regularization
│   └── synaptic_pruning.py   # [Phase 3] Fisher & RigL sparse training
│
├── environment/           # Simulated task environments
│   └── grid_world.py      # [Phase 2] Survival Grid World (Gymnasium)
│
└── tests/                 # Unit tests
    └── test_foundation.py # Verification of core components
```

---

## 🛠️ Installation & Getting Started

1.  **Clone and Navigate:**
    ```bash
    git clone https://github.com/ChaitanyaAnand/Phylos.git
    cd Phylos
    ```
2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run Tests:**
    ```bash
    python -m pytest tests/test_foundation.py -v
    ```

---

## 🔄 Git Context Alignment
This project is configured with the **Briefed CLI** tool. The file `CLAUDE.md` contains active git alignment logs between the `<!-- BRIEFED_GIT_CONTEXT_START -->` and `<!-- BRIEFED_GIT_CONTEXT_END -->` markers. The CLI automatically updates these markers after pulls, merges, or rebases to ensure AI agents stay aligned with workspace changes. Please refer to `CLAUDE.md` for specific development instructions and commands.
