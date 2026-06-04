"""
Hebbian Learning & Symmetry Realization.

This module implements bio-inspired local learning rules:
1. Basic Hebbian Rule.
2. Oja's PCA Rule (self-stabilizing weight growth).
3. BCM (Bienenstock-Cooper-Munro) sliding threshold rule (homoeostatic plasticity).
4. Kolen-Pollack weight symmetry enforcer to align forward and feedback parameters.

References:
- Oja, E. (1982). Simplified neuron model as a principal component analyzer.
- Bienenstock, E. L., Cooper, L. N., & Munro, P. W. (1982). Theory for the development of neuron selectivity.
- Kolen, J. F., & Pollack, J. B. (1994). Backpropagation without weight transport.
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Any, Optional

def hebbian_update(pre: torch.Tensor, post: torch.Tensor, lr: float) -> torch.Tensor:
    """
    Computes basic Hebbian update.
    
    Delta W = lr * (post.T @ pre) / batch_size
    
    Args:
        pre: Pre-synaptic activations of shape (batch_size, in_features).
        post: Post-synaptic activations of shape (batch_size, out_features).
        lr: Learning rate.
        
    Returns:
        Weight update of shape (out_features, in_features).
    """
    batch_size = pre.size(0)
    # Outer product over batch
    delta_W = (post.t() @ pre) / batch_size
    return lr * delta_W

def oja_update(pre: torch.Tensor, post: torch.Tensor, weight: torch.Tensor, lr: float) -> torch.Tensor:
    """
    Computes Oja's PCA rule update.
    
    Delta W = lr * (post.T @ pre - post^2 * W)
    This stabilizes Hebbian learning by enforcing orthonormal weight constraints.
    
    Args:
        pre: Pre-synaptic activations of shape (batch_size, in_features).
        post: Post-synaptic activations of shape (batch_size, out_features).
        weight: Current weight matrix of shape (out_features, in_features).
        lr: Learning rate.
        
    Returns:
        Weight update of shape (out_features, in_features).
    """
    batch_size = pre.size(0)
    # Hebbian term: (out_features, in_features)
    hebb_term = (post.t() @ pre) / batch_size
    # Weight decay term scaled by squared post-synaptic activity
    # post.pow(2).mean(dim=0) is (out_features,)
    decay_factor = post.pow(2).mean(dim=0).unsqueeze(1) # (out_features, 1)
    decay_term = decay_factor * weight                  # (out_features, in_features)
    
    return lr * (hebb_term - decay_term)

def bcm_update(
    pre: torch.Tensor,
    post: torch.Tensor,
    theta: torch.Tensor,
    lr: float
) -> torch.Tensor:
    """
    Computes Bienenstock-Cooper-Munro (BCM) update.
    
    Delta W = lr * ( (post * (post - theta)).T @ pre ) / batch_size
    
    Args:
        pre: Pre-synaptic activations of shape (batch_size, in_features).
        post: Post-synaptic activations of shape (batch_size, out_features).
        theta: Sliding thresholds of shape (out_features,).
        lr: Learning rate.
        
    Returns:
        Weight update of shape (out_features, in_features).
    """
    batch_size = pre.size(0)
    # Modulated postsynaptic activity: y * (y - theta)
    # post is (batch, out), theta is (out,) -> unsqueeze to (1, out) for broadcasting
    modulator = post * (post - theta.unsqueeze(0)) # (batch, out_features)
    delta_W = (modulator.t() @ pre) / batch_size
    return lr * delta_W

def update_bcm_threshold(
    post: torch.Tensor,
    theta: torch.Tensor,
    decay_rate: float,
    target_selectivity: float = 1.0
) -> torch.Tensor:
    """
    Updates the BCM sliding threshold.
    
    theta_new = (1 - decay) * theta + decay * (post^2 * target_selectivity)
    
    Args:
        post: Post-synaptic activations of shape (batch_size, out_features).
        theta: Current thresholds of shape (out_features,).
        decay_rate: Exponential moving average decay rate (alpha/tau).
        target_selectivity: Scaling factor for threshold selectivity.
        
    Returns:
        Updated threshold tensor of shape (out_features,).
    """
    mean_sq = post.pow(2).mean(dim=0) # (out_features,)
    # Exponential moving average update
    theta_new = (1.0 - decay_rate) * theta + decay_rate * mean_sq * target_selectivity
    return theta_new

def kolen_pollack_step(
    W_forward: torch.Tensor,
    W_feedback: torch.Tensor,
    update: torch.Tensor,
    lr: float,
    decay_rate: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Performs the Kolen-Pollack weight alignment step.
    
    W_forward = (1 - decay_rate) * W_forward + lr * update
    W_feedback = (1 - decay_rate) * W_feedback + lr * update.T
    
    Args:
        W_forward: Forward weights of shape (out_features, in_features).
        W_feedback: Feedback weights of shape (in_features, out_features).
        update: Alignment update tensor for forward weights of shape (out_features, in_features).
        lr: Learning rate for update.
        decay_rate: Weight decay parameter (lambda) shared between both weights.
        
    Returns:
        Tuple of (W_forward_new, W_feedback_new).
    """
    W_forward_new = (1.0 - decay_rate) * W_forward + lr * update
    W_feedback_new = (1.0 - decay_rate) * W_feedback + lr * update.t()
    return W_forward_new, W_feedback_new

class HebbianLinear(nn.Module):
    """
    Linear layer updated via local Hebbian mechanisms with optional Kolen-Pollack
    symmetry enforcer for forward/feedback alignment.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rule: str = "hebb",
        use_kp: bool = True,
        kp_decay: float = 1e-4,
        bcm_decay: float = 0.01,
        bias: bool = True
    ):
        """
        Args:
            in_features: Input features.
            out_features: Output features.
            rule: Local learning rule. One of ("hebb", "oja", "bcm").
            use_kp: If True, uses Kolen-Pollack symmetry enforcer.
            kp_decay: Decay rate for Kolen-Pollack alignment.
            bcm_decay: Decay rate for BCM sliding threshold.
            bias: Whether to use a bias term.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rule = rule.lower()
        self.use_kp = use_kp
        self.kp_decay = kp_decay
        self.bcm_decay = bcm_decay
        
        # Forward weights
        self.weight_forward = nn.Parameter(torch.randn(out_features, in_features) / (in_features ** 0.5))
        
        # Feedback weights: shape (in_features, out_features)
        if self.use_kp:
            # Initially asymmetric to prove convergence
            self.weight_feedback = nn.Parameter(torch.randn(in_features, out_features) / (out_features ** 0.5))
        else:
            self.register_parameter("weight_feedback", None)
            
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
            
        # BCM Sliding Threshold
        if self.rule == "bcm":
            self.register_buffer("bcm_theta", torch.ones(out_features))
        else:
            self.register_buffer("bcm_theta", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using forward weights."""
        return F.linear(x, self.weight_forward, self.bias)

    def local_learn(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        lr: float
    ) -> Dict[str, float]:
        """
        Executes Hebbian learning update and updates weights.
        
        Args:
            pre: Pre-synaptic activations.
            post: Post-synaptic activations.
            lr: Learning rate.
            
        Returns:
            Dictionary containing metrics (e.g. alignment error, threshold statistics).
        """
        # Detach inputs to avoid gradient tracking during local updates
        pre = pre.detach()
        post = post.detach()
        
        # Compute local update based on rule
        if self.rule == "hebb":
            update = (post.t() @ pre) / pre.size(0)
        elif self.rule == "oja":
            # Oja has its own decay built into the update
            hebb_term = (post.t() @ pre) / pre.size(0)
            decay_factor = post.pow(2).mean(dim=0).unsqueeze(1)
            # Normal Oja update (without the learning rate scaled yet)
            update = hebb_term - decay_factor * self.weight_forward
        elif self.rule == "bcm":
            # BCM update
            modulator = post * (post - self.bcm_theta.unsqueeze(0))
            update = (modulator.t() @ pre) / pre.size(0)
            # Update BCM sliding threshold
            with torch.no_grad():
                updated_theta = update_bcm_threshold(post, self.bcm_theta, self.bcm_decay)
                self.bcm_theta.copy_(updated_theta)
        else:
            raise ValueError(f"Unknown Hebbian rule: {self.rule}")

        # Apply update to weights
        with torch.no_grad():
            if self.use_kp:
                # Kolen-Pollack step
                # Both forward and feedback decay by kp_decay, and receive the update
                w_f, w_b = kolen_pollack_step(
                    self.weight_forward,
                    self.weight_feedback,
                    update,
                    lr,
                    self.kp_decay
                )
                self.weight_forward.copy_(w_f)
                self.weight_feedback.copy_(w_b)
            else:
                # Standard update without alignment
                self.weight_forward.add_(lr * update)
                
        # Metrics
        metrics = {
            "update_norm": update.norm().item(),
            "weight_norm": self.weight_forward.norm().item()
        }
        
        if self.use_kp:
            # Symmetry alignment error (MSE between forward and feedback.T)
            alignment_err = F.mse_loss(self.weight_forward, self.weight_feedback.t())
            metrics["alignment_error"] = alignment_err.item()
            
        if self.rule == "bcm":
            metrics["bcm_theta_mean"] = self.bcm_theta.mean().item()
            
        return metrics
