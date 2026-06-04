# PHYLOS AI Context & Development Guide

## Build and Test Commands
- Install dependencies: `pip install -r requirements.txt`
- Run all tests: `python -m pytest`
- Run specific test file: `python -m pytest tests/test_modules.py`
- Run training simulation: `python scripts/train.py`
- Run visualization: `python scripts/visualize.py`

## Code Style & Architecture Guidelines
- **Framework:** PyTorch 2.2+ for deep learning, NumPy for general utilities, Gymnasium for environment interface.
- **Typing:** Strict type hinting for all function arguments and return types.
- **Module Interface:** Every brain region module must subclass `BrainModule` and return a `ModuleOutput` dataclass.
- **Predictive Coding:** Use relaxation loops on state activations using the energy function $F$ and the Kolen-Pollack symmetry rule.
- **No Global Backpropagation:** Within-lifetime updates use Hebbian rules (`hebbian.py`) and prediction errors. Neuroevolution operates on configurations (`genome.py`).
- **File scheme:** Clickable links for all code symbols and files using `file:///` absolute paths.

<!-- BRIEFED_GIT_CONTEXT_START -->
<!-- Bounded Git context log (Briefed CLI auto-updates here) -->
<!-- BRIEFED_GIT_CONTEXT_END -->

<!-- BRIEFED_START -->
## [2026-06-04T22:28:39.373Z] b9d72f4f294df1518e412fa8e48868e8c8fe6e9f
FILES: README.md
ADDED: Detailed project overview for PHYLOS | Description of 6 brain-mimicking modules (Sensory Cortex, Prefrontal Cortex, Hippocampus, Limbic System, Cerebellum, Basal Ganglia) and Thalamus router | Explanation of 5 core learning mechanisms (local updates, predictive coding, Sinkhorn-Knopp routing, functional EWC, RigL) | Comprehensive project structure | Installation and testing instructions | Integration notes for Briefed CLI and CLAUDE.md
REMOVED: Brief, high-level project description
RENAMED:
DEPS: 109 additions, 2 deletions
<!-- BRIEFED_END -->