"""
Synaptic Pruning & Dynamic Regrowth (RigL).

This module implements:
1. Fisher-weighted local thresholds for pruning: Evaluates weight importance using
   first-order Taylor expansion (weight * gradient) or squared Fisher information.
2. RigL (Rigid Lasso / Regrowth) dynamic sparse training: Prunes the least important
   active connections and regrows connections in the inactive pool with the largest
   gradient magnitudes to maintain synaptic density and prevent representational death.
3. RigLController: Orchestrates sparse mask initialization, application, and updates
   during training.

References:
- Evci, U., et al. (2020). Rigging the Lottery: Making All Tickets Winners (RigL).
- Theis, L., et al. (2018). Faster gaze prediction with Fisher-pruned deep networks.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Any, Optional

def compute_importance_score(
    weight: torch.Tensor,
    gradient: torch.Tensor,
    score_type: str = "taylor"
) -> torch.Tensor:
    """
    Computes weight importance scores.
    
    Args:
        weight: Parameter weight tensor.
        gradient: Gradient tensor of the loss w.r.t the weight.
        score_type: One of:
            - 'taylor': |weight * gradient| (First-order Taylor expansion)
            - 'fisher': weight^2 * gradient^2 (Squared Fisher approximation)
            - 'magnitude': |weight| (Standard magnitude pruning)
            
    Returns:
        Importance score tensor of the same shape as weight.
    """
    score_type = score_type.lower()
    if score_type == "taylor":
        return torch.abs(weight * gradient)
    elif score_type == "fisher":
        return weight.pow(2) * gradient.pow(2)
    elif score_type == "magnitude":
        return torch.abs(weight)
    else:
        raise ValueError(f"Unknown score_type: {score_type}")

def fisher_prune_mask(
    weight: torch.Tensor,
    gradient: torch.Tensor,
    target_sparsity: float,
    score_type: str = "taylor"
) -> torch.Tensor:
    """
    Generates a binary mask based on Fisher or magnitude importance thresholds.
    
    Args:
        weight: Parameter weight tensor.
        gradient: Gradient tensor.
        target_sparsity: Fraction of weights to prune (between 0.0 and 1.0).
        score_type: Scoring method ('taylor', 'fisher', 'magnitude').
        
    Returns:
        Binary mask tensor of the same shape as weight (1.0 for active, 0.0 for pruned).
    """
    if target_sparsity <= 0.0:
        return torch.ones_like(weight)
    if target_sparsity >= 1.0:
        return torch.zeros_like(weight)
        
    scores = compute_importance_score(weight, gradient, score_type)
    flat_scores = scores.view(-1)
    k = int(target_sparsity * flat_scores.numel())
    
    if k <= 0:
        return torch.ones_like(weight)
        
    # Get the value at the k-th smallest index
    threshold = torch.topk(flat_scores, k=k, largest=False).values.max()
    
    mask = (scores >= threshold).to(torch.float32)
    return mask

def rigl_step(
    weight: torch.Tensor,
    mask: torch.Tensor,
    gradient: torch.Tensor,
    prune_rate: float,
    score_type: str = "taylor",
    regrowth_value: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Executes a RigL step (pruning least important active, regrowing largest gradient inactive).
    
    Args:
        weight: Weight parameter tensor.
        mask: Current binary mask (same shape).
        gradient: Gradient of the loss w.r.t the weight.
        prune_rate: Fraction of active synapses to drop and redistribute.
        score_type: Scoring method for pruning ('taylor', 'fisher', 'magnitude').
        regrowth_value: Initialization value for newly regrown connections.
        
    Returns:
        Tuple of (updated_weight, updated_mask).
    """
    # Ensure all inputs are detached from graph
    weight_val = weight.detach()
    mask_val = mask.detach().to(torch.float32)
    grad_val = gradient.detach()
    
    num_active = int(mask_val.sum().item())
    num_prune = int(num_active * prune_rate)
    
    if num_prune <= 0:
        return weight_val * mask_val, mask_val
        
    # 1. Compute importance scores
    scores = compute_importance_score(weight_val, grad_val, score_type)
    
    # We set scores of currently inactive weights to infinity so they are not pruned
    active_scores = torch.where(mask_val == 1.0, scores, torch.full_like(scores, float('inf')))
    flat_active_scores = active_scores.view(-1)
    
    # Find indices of the bottom `num_prune` active weights
    _, prune_indices = torch.topk(flat_active_scores, k=num_prune, largest=False)
    
    # Create intermediate pruned mask
    pruned_mask = mask_val.clone().view(-1)
    pruned_mask[prune_indices] = 0.0
    pruned_mask = pruned_mask.view_as(mask_val)
    
    # 2. Regrow weights from inactive pool based on gradient magnitude
    grad_magnitude = torch.abs(grad_val)
    # Set grad of active connections to -1.0 so they are not selected for regrowth
    inactive_grads = torch.where(pruned_mask == 0.0, grad_magnitude, torch.full_like(grad_magnitude, -1.0))
    flat_inactive_grads = inactive_grads.view(-1)
    
    # Find indices of the top `num_prune` inactive weights with largest gradient
    _, regrow_indices = torch.topk(flat_inactive_grads, k=num_prune, largest=True)
    
    # Create final updated mask
    updated_mask = pruned_mask.clone().view(-1)
    updated_mask[regrow_indices] = 1.0
    updated_mask = updated_mask.view_as(mask_val)
    
    # 3. Update weight tensor values
    updated_weight = weight_val.clone()
    # Find which weights were just regrown (updated_mask == 1 and pruned_mask == 0)
    regrown_mask = (updated_mask == 1.0) & (pruned_mask == 0.0)
    updated_weight[regrown_mask] = regrowth_value
    
    # Enforce hard zeros on pruned connections
    updated_weight = updated_weight * updated_mask
    
    return updated_weight, updated_mask

class RigLController:
    """
    Manages dynamic sparse training (RigL) across multiple parameters of a model.
    """
    def __init__(
        self,
        model: nn.Module,
        prune_rate: float = 0.3,
        score_type: str = "taylor",
        regrowth_value: float = 0.0
    ):
        """
        Args:
            model: PyTorch model containing the parameters.
            prune_rate: Drop fraction for RigL updates.
            score_type: Pruning score metric ('taylor', 'fisher', 'magnitude').
            regrowth_value: Initial value for regrown connections.
        """
        self.model = model
        self.prune_rate = prune_rate
        self.score_type = score_type
        self.regrowth_value = regrowth_value
        
        # Maps parameter name to a dictionary containing the parameter object and its mask
        self.sparse_params: Dict[str, Dict[str, Any]] = {}
        
    def register_parameter(
        self,
        name: str,
        param: nn.Parameter,
        target_sparsity: float
    ):
        """
        Registers a parameter for RigL sparse management.
        
        Args:
            name: Name of the parameter.
            param: nn.Parameter object.
            target_sparsity: Target sparsity level (between 0.0 and 1.0).
        """
        # Initialize mask with magnitude-based pruning
        with torch.no_grad():
            # Initial dummy gradient is zero
            grad = torch.zeros_like(param.data)
            mask = fisher_prune_mask(param.data, grad, target_sparsity, score_type="magnitude")
            param.copy_(param.data * mask)
            
        self.sparse_params[name] = {
            "param": param,
            "mask": mask,
            "target_sparsity": target_sparsity
        }
        
    def auto_register(self, target_sparsity: float):
        """
        Automatically registers all nn.Linear and nn.Conv2d weights in the model.
        
        Args:
            target_sparsity: Sparsity target for all registered layers.
        """
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                weight_name = f"{name}.weight"
                self.register_parameter(weight_name, module.weight, target_sparsity)
                
    def apply_masks(self):
        """
        Ensures that all managed parameters have hard zeros at pruned locations.
        
        Should be called before the forward pass (e.g. at the start of training steps).
        """
        with torch.no_grad():
            for name, data in self.sparse_params.items():
                param = data["param"]
                mask = data["mask"]
                param.copy_(param.data * mask)
                
    def step(self) -> Dict[str, float]:
        """
        Executes a RigL step for all registered parameters.
        
        Uses parameter gradients to prune and regrow connections.
        
        Returns:
            Dictionary containing metrics (e.g., active weights, average gradient magnitudes).
        """
        metrics = {}
        
        for name, data in self.sparse_params.items():
            param = data["param"]
            mask = data["mask"]
            
            if param.grad is None:
                # Skip if no gradients computed yet
                continue
                
            # Perform RigL step
            with torch.no_grad():
                updated_weight, updated_mask = rigl_step(
                    weight=param,
                    mask=mask,
                    gradient=param.grad,
                    prune_rate=self.prune_rate,
                    score_type=self.score_type,
                    regrowth_value=self.regrowth_value
                )
                param.copy_(updated_weight)
                # Store new mask
                data["mask"] = updated_mask.clone()
                
            metrics[f"{name}_active"] = float(updated_mask.sum().item())
            metrics[f"{name}_total"] = float(updated_mask.numel())
            metrics[f"{name}_sparsity"] = 1.0 - (metrics[f"{name}_active"] / metrics[f"{name}_total"])
            
        return metrics
