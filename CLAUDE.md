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