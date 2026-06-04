import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

@dataclass
class BrainState:
    """Global dynamic state tracking variables for the entire brain."""
    step: int = 0
    energy: float = 100.0
    developmental_stage: str = "birth"
    active_modules: List[str] = field(default_factory=list)
    plasticity_multipliers: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ModuleOutput:
    """Standardized output structure for every BrainModule."""
    activations: torch.Tensor             # Main outputs projected to routing dimension
    predictions: Optional[torch.Tensor] = None  # Generative prediction (for predictive coding)
    errors: Optional[torch.Tensor] = None       # Local prediction errors
    sparsity: float = 0.0                       # Measured activation sparsity (0.0 to 1.0)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class BrainMessage:
    """Message packet routed between brain modules."""
    source: str
    target: str  # Module name or "broadcast"
    content: torch.Tensor
    priority: float = 1.0  # Dynamic priority (0.0 to 1.0) modulated by drives
    message_type: str = "activation"  # "activation", "prediction", "error", "drive", "gate"

class BrainModule(nn.Module):
    """Abstract base class for all brain region modules (Sensory, PFC, HPC, etc.)."""
    def __init__(self, name: str):
        super().__init__()
        self.name = name

    def forward(self, inputs: Dict[str, torch.Tensor], state: BrainState) -> ModuleOutput:
        """
        Processes inputs from other modules and updates internal activation states.
        
        Args:
            inputs: Dict mapping source module names to input tensors.
            state: Global BrainState tracking developmental schedule, energy, etc.
        """
        raise NotImplementedError("Each brain module must implement its own forward pass.")

    def local_learn(self, inputs: Dict[str, torch.Tensor], outputs: ModuleOutput, state: BrainState) -> Dict[str, Any]:
        """
        Executes Hebbian, predictive coding, or local reward-prediction error (RPE) update rules.
        Does NOT rely on global backpropagation.
        
        Returns:
            Dict containing learning statistics (e.g. weight delta norms, learning rates).
        """
        # Default behavior: No-op for static or non-plastic modules
        return {}

    def get_sparsity(self) -> float:
        """Returns the current activation sparsity percentage (fraction of near-zero activations)."""
        return 0.0

    def prune_synapses(self, threshold: float) -> Dict[str, int]:
        """Prunes connections with magnitudes below the threshold."""
        return {"pruned_count": 0}

    def get_evolvable_params(self) -> Dict[str, Any]:
        """Extracts evolvable architectural parameters/hyperparameters for the genome."""
        return {}
