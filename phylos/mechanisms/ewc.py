"""
Functional Elastic Weight Consolidation (fEWC).

This module implements Functional EWC, which regularizes network parameters
by penalizing divergence in output space (function space) rather than weight space.
This makes EWC fully compatible with dynamic structural modifications (e.g., adding/removing
nodes or layers during neuroevolution) where parameter shapes and alignments change.

References:
- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks.
- Benjamin, M., et al. (2018). Measuring and regularizing with Functional EWC.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Callable, Dict, Any

class FunctionalEWC:
    """
    Functional Elastic Weight Consolidation (fEWC).
    
    Penalizes output divergence on an anchor dataset to preserve behaviors
    across genome mutations, structural changes, or training steps.
    """
    def __init__(
        self,
        anchor_inputs: torch.Tensor,
        anchor_outputs: torch.Tensor,
        weight: float = 1.0,
        output_type: str = "categorical"
    ):
        """
        Args:
            anchor_inputs: Reference input tensor.
            anchor_outputs: Reference output tensor (e.g. target logits or activations).
            weight: Scaling factor for the fEWC penalty.
            output_type: Format of model outputs. One of ("categorical", "gaussian", "continuous").
        """
        self.anchor_inputs = anchor_inputs.detach()
        self.anchor_outputs = anchor_outputs.detach()
        self.weight = weight
        self.output_type = output_type.lower()
        
        if self.output_type not in ("categorical", "gaussian", "continuous", "mse"):
            raise ValueError(
                f"Invalid output_type '{output_type}'. Expected 'categorical', 'gaussian', or 'continuous'."
            )

    @classmethod
    def create_anchor(
        cls,
        model: nn.Module,
        anchor_inputs: torch.Tensor,
        weight: float = 1.0,
        output_type: str = "categorical",
        eval_fn: Optional[Callable[[nn.Module, torch.Tensor], torch.Tensor]] = None
    ) -> "FunctionalEWC":
        """
        Factory method to construct a FunctionalEWC anchor by evaluating a reference model.
        
        Args:
            model: The reference PyTorch model.
            anchor_inputs: The input tensor to evaluate.
            weight: Scaling factor for the fEWC penalty.
            output_type: Format of model outputs. One of ("categorical", "gaussian", "continuous").
            eval_fn: Optional custom evaluation function. If None, uses model(anchor_inputs).
            
        Returns:
            An instance of FunctionalEWC.
        """
        model.eval()
        with torch.no_grad():
            if eval_fn is not None:
                anchor_outputs = eval_fn(model, anchor_inputs)
            else:
                out = model(anchor_inputs)
                # Handle dictionary output (if model returns dict or dataclass)
                if isinstance(out, dict):
                    # Check common keys
                    if "activations" in out:
                        anchor_outputs = out["activations"]
                    elif "logits" in out:
                        anchor_outputs = out["logits"]
                    else:
                        anchor_outputs = list(out.values())[0]
                # Handle BrainModule output dataclass (ModuleOutput)
                elif hasattr(out, "activations"):
                    anchor_outputs = getattr(out, "activations")
                elif isinstance(out, tuple):
                    anchor_outputs = out[0]
                else:
                    anchor_outputs = out
                    
        return cls(
            anchor_inputs=anchor_inputs,
            anchor_outputs=anchor_outputs,
            weight=weight,
            output_type=output_type
        )

    def compute_penalty_from_outputs(self, current_outputs: torch.Tensor) -> torch.Tensor:
        """
        Computes the divergence penalty given the current model's outputs.
        
        Args:
            current_outputs: Outputs of the current model on the anchor inputs.
            
        Returns:
            Scalar penalty tensor.
        """
        if self.output_type == "categorical":
            # Reference output is expected to be logit space. Compute KL(P_ref || P_curr)
            p_ref = F.softmax(self.anchor_outputs, dim=-1)
            log_p = F.log_softmax(current_outputs, dim=-1)
            # F.kl_div(input, target) expects log-probabilities for input, probabilities for target.
            kl = F.kl_div(log_p, p_ref, reduction="batchmean")
            return self.weight * kl
            
        elif self.output_type == "gaussian":
            # Output represents diagonal Gaussian parameterization [means, log_stds]
            # split along the last dimension
            mid = self.anchor_outputs.size(-1) // 2
            mu_ref, log_std_ref = self.anchor_outputs.split(mid, dim=-1)
            mu_curr, log_std_curr = current_outputs.split(mid, dim=-1)
            
            std_ref = torch.exp(log_std_ref)
            std_curr = torch.exp(log_std_curr)
            
            # Analytical KL divergence between diagonal Gaussians: KL(N(mu_ref, std_ref^2) || N(mu_curr, std_curr^2))
            kl = (log_std_curr - log_std_ref) + (std_ref.pow(2) + (mu_ref - mu_curr).pow(2)) / (2.0 * std_curr.pow(2) + 1e-8) - 0.5
            return self.weight * kl.sum(dim=-1).mean()
            
        elif self.output_type in ("continuous", "mse"):
            # Simple Mean Squared Error for regression/continuous actions
            return self.weight * F.mse_loss(current_outputs, self.anchor_outputs)
            
        else:
            raise ValueError(f"Unsupported output type: {self.output_type}")

    def compute_penalty(
        self,
        current_model: nn.Module,
        eval_fn: Optional[Callable[[nn.Module, torch.Tensor], torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Evaluates the current model on the anchor inputs and computes the penalty.
        
        Args:
            current_model: The updated/mutated PyTorch model to evaluate.
            eval_fn: Optional custom evaluation function. If None, uses model(anchor_inputs).
            
        Returns:
            Scalar penalty tensor.
        """
        # Do not run in eval() mode if gradients are needed for training
        if eval_fn is not None:
            current_outputs = eval_fn(current_model, self.anchor_inputs)
        else:
            out = current_model(self.anchor_inputs)
            if isinstance(out, dict):
                if "activations" in out:
                    current_outputs = out["activations"]
                elif "logits" in out:
                    current_outputs = out["logits"]
                else:
                    current_outputs = list(out.values())[0]
            elif hasattr(out, "activations"):
                current_outputs = getattr(out, "activations")
            elif isinstance(out, tuple):
                current_outputs = out[0]
            else:
                current_outputs = out
                
        return self.compute_penalty_from_outputs(current_outputs)
