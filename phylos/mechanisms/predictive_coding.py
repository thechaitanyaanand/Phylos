"""
Predictive Coding Mechanisms.

This module implements hierarchical predictive coding mechanisms, including:
1. Leaky-GELU state updates for smoother, non-dying state transitions.
2. Bounded log-precision parameters to weigh prediction errors dynamically.
3. Variational free energy minimization using relaxation loops.

References:
- Rao, R. P., & Ballard, D. H. (1999). Predictive coding in the visual cortex.
- Friston, K. (2005). A theory of cortical responses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Any, Optional

def leaky_gelu(x: torch.Tensor, alpha: float = 0.05) -> torch.Tensor:
    """
    Leaky Gaussian Error Linear Unit (Leaky-GELU).
    
    Provides a smooth activation for positive inputs similar to GELU,
    but retains a small linear slope (alpha) for negative inputs. This
    prevents dying gradient and representational death in predictive coding state relaxation.
    
    Args:
        x: Input tensor.
        alpha: Leak coefficient for negative inputs.
        
    Returns:
        Activated tensor.
    """
    return torch.where(x >= 0.0, F.gelu(x), alpha * x)

def leaky_gelu_derivative(x: torch.Tensor, alpha: float = 0.05) -> torch.Tensor:
    """
    Analytical derivative of Leaky-GELU with respect to input.
    
    The derivative of GELU(x) is:
        d/dx GELU(x) = cdf(x) + x * pdf(x)
    where cdf is the standard normal CDF and pdf is the standard normal PDF.
    For x < 0, the derivative is alpha.
    
    Args:
        x: Input tensor.
        alpha: Leak coefficient for negative inputs.
        
    Returns:
        Derivative tensor.
    """
    # Standard normal CDF and PDF constants
    # CDF(x) = 0.5 * (1 + erf(x / sqrt(2)))
    # PDF(x) = exp(-x^2 / 2) / sqrt(2 * pi)
    sqrt_two = 1.4142135623730951
    sqrt_two_pi = 2.5066282746310002
    
    cdf = 0.5 * (1.0 + torch.erf(x / sqrt_two))
    pdf = torch.exp(-0.5 * x.pow(2)) / sqrt_two_pi
    gelu_deriv = cdf + x * pdf
    
    return torch.where(x >= 0.0, gelu_deriv, torch.full_like(x, alpha))

class PredictiveCodingLayer(nn.Module):
    """
    A single layer in a hierarchical predictive coding network.
    
    Responsible for generating predictions for the layer below it,
    computing local prediction errors, and maintaining its own
    precision weighting parameters.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        alpha: float = 0.05,
        min_log_precision: float = -5.0,
        max_log_precision: float = 5.0
    ):
        """
        Args:
            in_features: Dimensionality of the target/error input (layer l-1).
            out_features: Dimensionality of this layer's state (layer l).
            alpha: Leaky-GELU leak coefficient.
            min_log_precision: Lower bound for log-precision parameters.
            max_log_precision: Upper bound for log-precision parameters.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.min_log_precision = min_log_precision
        self.max_log_precision = max_log_precision
        
        # Feedback weight mapping state x_l (out_features) to prediction mu_{l-1} (in_features)
        self.weight = nn.Parameter(torch.randn(in_features, out_features) / (out_features ** 0.5))
        self.bias = nn.Parameter(torch.zeros(in_features))
        
        # Bounded log-precision parameter for each feature dimension of the error at l-1
        self.log_precision = nn.Parameter(torch.zeros(in_features))
        
    def get_precision(self) -> torch.Tensor:
        """Returns the bounded precision vector (exp(clamped_log_precision))."""
        clamped = torch.clamp(self.log_precision, self.min_log_precision, self.max_log_precision)
        return torch.exp(clamped)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Generates predictions for the layer below.
        
        Args:
            state: State activation x_l of shape (batch_size, out_features).
            
        Returns:
            Prediction mu_{l-1} of shape (batch_size, in_features).
        """
        raw_prediction = F.linear(state, self.weight, self.bias)
        return leaky_gelu(raw_prediction, self.alpha)

class PredictiveCodingNetwork(nn.Module):
    """
    Orchestrates a multi-layer hierarchical predictive coding system.
    
    Optimizes state activations (inference) and parameters (learning)
    by minimizing the global Variational Free Energy.
    """
    def __init__(
        self,
        layer_dims: List[int],
        alpha: float = 0.05,
        min_log_precision: float = -5.0,
        max_log_precision: float = 5.0
    ):
        """
        Args:
            layer_dims: List of dimensions from bottom to top.
                        e.g., [input_dim, hidden_dim_1, hidden_dim_2, top_dim]
            alpha: Leaky-GELU leak coefficient.
            min_log_precision: Lower bound for log-precision parameters.
            max_log_precision: Upper bound for log-precision parameters.
        """
        super().__init__()
        self.layer_dims = layer_dims
        self.alpha = alpha
        self.min_log_precision = min_log_precision
        self.max_log_precision = max_log_precision
        
        self.layers = nn.ModuleList([
            PredictiveCodingLayer(
                in_features=layer_dims[l],
                out_features=layer_dims[l+1],
                alpha=alpha,
                min_log_precision=min_log_precision,
                max_log_precision=max_log_precision
            )
            for l in range(len(layer_dims) - 1)
        ])
        
        # Prior log-precision parameter for the top layer state
        self.top_log_precision = nn.Parameter(torch.zeros(layer_dims[-1]))
        
    def get_top_precision(self) -> torch.Tensor:
        """Returns the bounded precision vector for the top layer."""
        clamped = torch.clamp(self.top_log_precision, self.min_log_precision, self.max_log_precision)
        return torch.exp(clamped)

    def initialize_states(self, y: torch.Tensor) -> List[torch.Tensor]:
        """
        Initializes internal states using a feedforward projection of the input.
        
        Args:
            y: Input tensor (sensory input) of shape (batch_size, layer_dims[0]).
            
        Returns:
            List of state tensors (membrane potentials u_l) starting from layer 0.
        """
        batch_size = y.size(0)
        states_u = []
        current = y
        
        # Approximate feedforward pass using transposed feedback weights to initialize
        for layer in self.layers:
            # Transposed feedforward projection: shape (batch, out_features)
            # W is (in_features, out_features). W.T is (out_features, in_features).
            projected = F.linear(current, layer.weight.t())
            # Store internal membrane potential u (unactivated state)
            states_u.append(projected.detach().clone())
            current = leaky_gelu(projected, self.alpha)
            
        return states_u

    def compute_free_energy(self, y: torch.Tensor, states_u: List[torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Computes the Variational Free Energy F of the network.
        
        F = sum_l ( 0.5 * precision_l * ||error_l||^2 - 0.5 * sum(log_precision_l) )
        
        Args:
            y: Sensory input of shape (batch_size, layer_dims[0]).
            states_u: List of internal state tensors u_l.
            
        Returns:
            Tuple of (total_free_energy, dict_of_individual_errors_and_precisions).
        """
        batch_size = y.size(0)
        total_f = torch.tensor(0.0, device=y.device)
        
        # Compute activations x_l = leaky_gelu(u_l)
        activations = [leaky_gelu(u, self.alpha) for u in states_u]
        
        # 1. Input layer prediction error: e_input = y - mu_input
        mu_input = self.layers[0](activations[0])
        e_input = y - mu_input
        precision_input = self.layers[0].get_precision()
        log_prec_input = torch.clamp(self.layers[0].log_precision, self.min_log_precision, self.max_log_precision)
        
        # F_input contribution
        f_input = 0.5 * (precision_input * e_input.pow(2)).sum() - 0.5 * batch_size * log_prec_input.sum()
        total_f = total_f + f_input
        
        details = {
            "error_input": e_input,
            "precision_input": precision_input,
            "f_input": f_input
        }
        
        # 2. Intermediate layers error: e_l = x_l - mu_l
        for l in range(len(self.layers) - 1):
            x_curr = activations[l]
            mu_curr = self.layers[l+1](activations[l+1])
            e_curr = x_curr - mu_curr
            precision_curr = self.layers[l+1].get_precision()
            log_prec_curr = torch.clamp(self.layers[l+1].log_precision, self.min_log_precision, self.max_log_precision)
            
            f_curr = 0.5 * (precision_curr * e_curr.pow(2)).sum() - 0.5 * batch_size * log_prec_curr.sum()
            total_f = total_f + f_curr
            
            details[f"error_{l}"] = e_curr
            details[f"precision_{l}"] = precision_curr
            details[f"f_{l}"] = f_curr
            
        # 3. Top layer prior error (relative to 0): e_top = x_top
        x_top = activations[-1]
        e_top = x_top # prior prediction is zero
        precision_top = self.get_top_precision()
        log_prec_top = torch.clamp(self.top_log_precision, self.min_log_precision, self.max_log_precision)
        
        f_top = 0.5 * (precision_top * e_top.pow(2)).sum() - 0.5 * batch_size * log_prec_top.sum()
        total_f = total_f + f_top
        
        details["error_top"] = e_top
        details["precision_top"] = precision_top
        details["f_top"] = f_top
        
        return total_f / batch_size, details

    def infer_states(
        self,
        y: torch.Tensor,
        steps: int = 20,
        lr_state: float = 0.1,
        init_states_u: Optional[List[torch.Tensor]] = None
    ) -> List[torch.Tensor]:
        """
        Updates the internal states (u_l) to minimize Variational Free Energy.
        
        This constitutes the dynamic inference relaxation loop.
        
        Args:
            y: Input tensor of shape (batch_size, layer_dims[0]).
            steps: Number of relaxation steps.
            lr_state: Gradient descent step size for states.
            init_states_u: Optional pre-initialized state tensors.
            
        Returns:
            List of optimized internal state tensors u_l (detached).
        """
        if init_states_u is None:
            states_u = self.initialize_states(y)
        else:
            states_u = [u.clone().detach() for u in init_states_u]
            
        for u in states_u:
            u.requires_grad_(True)
            
        for _ in range(steps):
            # Compute total free energy
            f, _ = self.compute_free_energy(y, states_u)
            
            # Compute gradients of F w.r.t states u
            grads = torch.autograd.grad(f, states_u, retain_graph=False)
            
            # Update states using gradient descent
            with torch.no_grad():
                for u, grad in zip(states_u, grads):
                    u.sub_(lr_state * grad)
                    
            # Reset gradients and detach to prevent memory leaks, then re-enable grad tracking
            states_u = [u.detach().clone().requires_grad_(True) for u in states_u]
            
        return [u.detach() for u in states_u]

    def update_parameters(
        self,
        y: torch.Tensor,
        states_u: List[torch.Tensor],
        lr_weights: float = 0.01,
        lr_precision: float = 0.01
    ) -> Dict[str, float]:
        """
        Performs parameter updates (weights, biases, and log-precisions) to minimize Free Energy.
        
        Args:
            y: Input tensor.
            states_u: Converged internal states.
            lr_weights: Learning rate for weights and biases.
            lr_precision: Learning rate for log-precisions.
            
        Returns:
            Dictionary of metrics (e.g. loss value, parameter norms).
        """
        # Detach states so gradients flow only to parameters
        states_u_detached = [u.detach() for u in states_u]
        
        # Calculate free energy
        f, details = self.compute_free_energy(y, states_u_detached)
        
        # Zero current gradients for network parameters
        self.zero_grad()
        
        # Backward pass to accumulate gradients on parameters
        f.backward()
        
        # Manual parameter updates (or could use an optimizer, but manual maintains local flavor)
        with torch.no_grad():
            # Update layer parameters
            for layer in self.layers:
                layer.weight.sub_(lr_weights * layer.weight.grad)
                layer.bias.sub_(lr_weights * layer.bias.grad)
                layer.log_precision.sub_(lr_precision * layer.log_precision.grad)
                
                # Clamp log-precision parameter to bounds
                layer.log_precision.clamp_(self.min_log_precision, self.max_log_precision)
                
            # Update top prior log-precision
            self.top_log_precision.sub_(lr_precision * self.top_log_precision.grad)
            self.top_log_precision.clamp_(self.min_log_precision, self.max_log_precision)
            
        return {
            "free_energy": f.item(),
            "top_precision_mean": self.get_top_precision().mean().item(),
            "input_precision_mean": self.layers[0].get_precision().mean().item()
        }
