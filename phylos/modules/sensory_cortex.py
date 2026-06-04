import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional
from phylos.modules.base import BrainModule, ModuleOutput, BrainState
from phylos.core.genome import PhylosGenome

def leaky_gelu(x: torch.Tensor, negative_slope: float = 0.1) -> torch.Tensor:
    """Leaky GELU activation function: GELU for positive values, linear leak for negative."""
    return torch.where(x > 0.0, nn.functional.gelu(x), negative_slope * x)

def gabor_kernel(kernel_size: int, theta: float, Lambda: float, psi: float, sigma: float, gamma: float) -> torch.Tensor:
    """Generates a 2D Gabor filter kernel."""
    half_size = kernel_size // 2
    coords = torch.arange(-half_size, half_size + 1, dtype=torch.float32)
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)
    
    gb = torch.exp(-0.5 * (x_theta**2 + gamma**2 * y_theta**2) / (sigma**2)) * torch.cos(2 * np.pi * x_theta / Lambda + psi)
    return gb

class SensoryCortex(BrainModule):
    """
    Sensory Cortex Module representing early sensory visual/sensory processing pathways:
    - V1: Innate, static 2D Gabor filter bank for edge detection (no gradients).
    - V2: Learned convolutions with lateral inhibition for contrast enhancement.
    - IT: Learned mapping to object-level categories with top-k sparsity constraints.
    - Predictive Coding: Generates top-down predictions and computes prediction errors.
      Refines states iteratively using a relaxation pass before returning the activations.
    """
    def __init__(self, name: str, routing_dim: int, genome: Optional[PhylosGenome] = None):
        super().__init__(name)
        self.routing_dim = routing_dim
        
        # Load genome hyperparams
        if genome is None:
            genome = PhylosGenome()
            
        self.hebbian_rate = genome.hebbian_rate
        self.target_sparsity = genome.target_sparsity
        self.edge_detector_strength = genome.edge_detector_strength
        
        self.num_categories = 128
        self.sparsity_k = max(1, int(self.num_categories * self.target_sparsity))
        
        # 1. V1 Gabor Filter Bank (Static Priors)
        self._init_v1_gabor()
        
        # 2. V2 Convolution Layers with Lateral Inhibition
        self.v2_conv = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        self.lateral_coeff = nn.Parameter(torch.tensor(0.2))
        
        # 3. IT Categories Representation Layer
        # Assuming V2 output size of [Batch, 16, 16, 16], flatten size is 4096
        self.it_linear = nn.Linear(4096, self.num_categories)
        self.out_proj = nn.Linear(self.num_categories, routing_dim)
        self.error_out_proj = nn.Linear(4096, routing_dim)
        
        # 4. Top-Down Context Feedback Layer (from routing dimension to IT categories)
        self.feedback_proj_layer = nn.Linear(routing_dim, self.num_categories)
        
        # 5. Predictive Coding (Prediction & Error Projections)
        self.pred_v1 = nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=3, padding=1)
        self.pred_v2_linear = nn.Linear(self.num_categories, 4096)
        
        self.err_proj_01 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.err_proj_12 = nn.Linear(4096, self.num_categories)
        
        # State tracker for local_learn
        self._last_states = {}
        self.optimizer = None
        self.last_sparsity = 0.0

    def _init_v1_gabor(self) -> None:
        """Initializes frozen Gabor filters with different orientations."""
        kernel_size = 5
        orientations = [0, np.pi/8, np.pi/4, 3*np.pi/8, np.pi/2, 5*np.pi/8, 3*np.pi/4, 7*np.pi/8]
        kernels = []
        for theta in orientations:
            kernel = gabor_kernel(
                kernel_size=kernel_size,
                theta=theta,
                Lambda=3.0,
                psi=0.0,
                sigma=1.5,
                gamma=0.5
            )
            # Scale by genetic edge detector strength
            kernels.append(kernel * self.edge_detector_strength)
            
        # Shape [8, 1, 5, 5]
        kernels_tensor = torch.stack(kernels, dim=0).unsqueeze(1)
        
        # Define conv layer and freeze it
        self.v1_conv = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=kernel_size, padding=2, bias=False)
        self.v1_conv.weight.data.copy_(kernels_tensor)
        self.v1_conv.weight.requires_grad = False

    def _apply_top_k(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Applies k-Winners-Take-All (kWTA) sparsity constraint on IT category activations."""
        if k >= x.shape[-1]:
            return x
        topk_vals, _ = torch.topk(x, k, dim=-1)
        kth_val = topk_vals[:, -1:]  # [Batch, 1]
        mask = (x >= kth_val).to(x.dtype)
        return x * mask

    def forward(self, inputs: Dict[str, torch.Tensor], state: BrainState) -> ModuleOutput:
        """
        Runs the SensoryCortex forward pass including raw input projection, V1 Gabor filtering,
        and the predictive coding relaxation loop.
        """
        device = next(self.parameters()).device
        x_raw = inputs.get("raw")
        if x_raw is None:
            # Fallback if no raw input is provided
            batch_size = 1
            for v in inputs.values():
                batch_size = v.shape[0]
                break
            x_raw = torch.zeros((batch_size, 10), device=device) # Default size 10
            
        batch_size = x_raw.shape[0]
        obs_dim = x_raw.shape[1]
        
        # Project raw input to 2D image representation [Batch, 1, 16, 16] if it is 1D
        if len(x_raw.shape) == 2:
            if not hasattr(self, "input_proj") or self.input_proj.in_features != obs_dim:
                self.input_proj = nn.Linear(obs_dim, 256, device=device)
                self.reconstruction_proj = nn.Linear(8 * 16 * 16, obs_dim, device=device)
                # Initialize reconstruction weights to prevent large initial output
                nn.init.xavier_uniform_(self.input_proj.weight)
                nn.init.xavier_uniform_(self.reconstruction_proj.weight)
            
            x_proj = leaky_gelu(self.input_proj(x_raw)).view(batch_size, 1, 16, 16)
        else:
            x_proj = x_raw.to(device)
            
        # V1 edge detector prior (frozen Gabor filtering)
        x_0 = self.v1_conv(x_proj)
        
        # Gather top-down feedback from other active modules
        feedback_tensors = [v.to(device) for k, v in inputs.items() if k != "raw"]
        if feedback_tensors:
            feedback_combined = torch.stack(feedback_tensors, dim=0).sum(dim=0)
            feedback_proj = leaky_gelu(self.feedback_proj_layer(feedback_combined))
        else:
            feedback_proj = None
            
        # Initialize representation states for V2 (x_1) and IT (x_2) using feedforward pass
        # V2 Convolution
        v2_raw = self.v2_conv(x_0)
        # Divisive/subtractive lateral inhibition
        lat_inhib = nn.functional.avg_pool2d(v2_raw, kernel_size=3, stride=1, padding=1)
        x_1_init = leaky_gelu(v2_raw - self.lateral_coeff * lat_inhib)
        
        # IT Category Projection
        it_raw = self.it_linear(x_1_init.view(batch_size, -1))
        if feedback_proj is not None:
            it_raw = it_raw + feedback_proj
        x_2_init = self._apply_top_k(leaky_gelu(it_raw), self.sparsity_k)
        
        # Run Predictive Coding Relaxation Pass
        # Minimizes prediction mismatch iteratively
        x_1 = x_1_init.clone()
        x_2 = x_2_init.clone()
        
        num_relaxation_steps = 3
        alpha = 0.1  # Relaxation step size
        
        for _ in range(num_relaxation_steps):
            # 1. Top-down predictions
            hat_x0 = leaky_gelu(self.pred_v1(x_1))
            hat_x1 = leaky_gelu(self.pred_v2_linear(x_2).view(batch_size, 16, 16, 16))
            
            # 2. Prediction errors
            e_0 = x_0 - hat_x0
            e_1 = x_1 - hat_x1
            
            # 3. Compute update directions
            # V2 state (x_1) minimizes prediction error and receives feedforward error
            dx_1 = self.err_proj_01(e_0) - e_1
            # IT state (x_2) receives bottom-up prediction error from V2
            dx_2 = self.err_proj_12(e_1.view(batch_size, -1))
            
            # Add top-down context feedback to IT update if present
            if feedback_proj is not None:
                dx_2 = dx_2 + feedback_proj
                
            # 4. Apply updates
            x_1 = leaky_gelu(x_1 + alpha * dx_1)
            x_2 = self._apply_top_k(leaky_gelu(x_2 + alpha * dx_2), self.sparsity_k)
            
        # Re-compute final predictions and errors for output statistics
        final_hat_x0 = leaky_gelu(self.pred_v1(x_1))
        final_e_1 = x_1 - leaky_gelu(self.pred_v2_linear(x_2).view(batch_size, 16, 16, 16))
        
        # Final outputs
        activations = self.out_proj(x_2)
        
        # Generate reconstructed raw input
        if hasattr(self, "reconstruction_proj"):
            hat_raw = self.reconstruction_proj(final_hat_x0.view(batch_size, -1))
        else:
            hat_raw = final_hat_x0
            
        # Error signal projected to routing dimensions
        error_signal = self.error_out_proj(final_e_1.view(batch_size, -1))
        
        # Measure activation sparsity in IT layer
        sparsity = (x_2 == 0.0).float().mean().item()
        self.last_sparsity = sparsity
        
        # Store states locally for local_learn update pass
        self._last_states = {
            "x_0": x_0.detach(),
            "x_1": x_1.detach(),
            "x_2": x_2.detach(),
            "raw_input": x_raw.detach(),
            "lat_inhib": lat_inhib.detach(),
            "feedback_proj": feedback_proj.detach() if feedback_proj is not None else None
        }
        
        return ModuleOutput(
            activations=activations,
            predictions=hat_raw,
            errors=error_signal,
            sparsity=sparsity,
            metadata={"x_1": x_1, "x_2": x_2}
        )

    def local_learn(self, inputs: Dict[str, torch.Tensor], outputs: ModuleOutput, state: BrainState) -> Dict[str, Any]:
        """
        Applies local Predictive Coding learning rules to update weights to minimize local errors.
        Does not use global backpropagation.
        """
        if not self._last_states:
            return {}
            
        x_0 = self._last_states["x_0"]
        x_1 = self._last_states["x_1"]
        x_2 = self._last_states["x_2"]
        raw_input = self._last_states["raw_input"]
        lat_inhib = self._last_states["lat_inhib"]
        feedback_proj = self._last_states["feedback_proj"]
        
        batch_size = x_0.shape[0]
        device = x_0.device
        
        # Initialize local optimizer if not present
        if self.optimizer is None:
            trainable_params = [p for p in self.parameters() if p.requires_grad]
            self.optimizer = torch.optim.Adam(trainable_params, lr=self.hebbian_rate)
            
        # Adjust learning rate based on developmental stage critical periods
        p_mult = state.plasticity_multipliers.get(self.name, 1.0)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.hebbian_rate * p_mult
            
        # Local Reconstruction / Prediction Losses
        # 1. V2 predicts V1
        hat_x0 = leaky_gelu(self.pred_v1(x_1))
        loss_v1 = nn.functional.mse_loss(hat_x0, x_0)
        
        # 2. IT predicts V2
        hat_x1 = leaky_gelu(self.pred_v2_linear(x_2).view(batch_size, 16, 16, 16))
        loss_v2 = nn.functional.mse_loss(hat_x1, x_1)
        
        # 3. Feedforward V2 convolution
        v2_raw = self.v2_conv(x_0)
        v2_out = leaky_gelu(v2_raw - self.lateral_coeff * lat_inhib)
        loss_ff_v2 = nn.functional.mse_loss(v2_out, x_1)
        
        # 4. Feedforward IT mapping
        it_raw = self.it_linear(x_1.view(batch_size, -1))
        if feedback_proj is not None:
            it_raw = it_raw + feedback_proj
        loss_ff_it = nn.functional.mse_loss(it_raw, x_2)
        
        # 5. Raw input reconstruction loss
        loss_raw = 0.0
        if hasattr(self, "reconstruction_proj"):
            hat_raw = self.reconstruction_proj(hat_x0.view(batch_size, -1))
            loss_raw = nn.functional.mse_loss(hat_raw, raw_input)
            
        # Total local cost
        total_loss = loss_v1 + loss_v2 + loss_ff_v2 + loss_ff_it + loss_raw
        
        # Optimize weights
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], 1.0)
        self.optimizer.step()
        
        return {
            "local_loss": total_loss.item(),
            "loss_v1_prediction": loss_v1.item(),
            "loss_v2_prediction": loss_v2.item(),
            "loss_input_reconstruction": loss_raw.item() if isinstance(loss_raw, torch.Tensor) else loss_raw,
            "plasticity_multiplier": p_mult
        }

    def get_sparsity(self) -> float:
        """Returns the measured sparsity of the last IT activations."""
        return self.last_sparsity

    def prune_synapses(self, threshold: float) -> Dict[str, int]:
        """Prunes small connections to consolidate pathways."""
        pruned_count = 0
        with torch.no_grad():
            for name, param in self.named_parameters():
                if "weight" in name and param.requires_grad:
                    mask = torch.abs(param) >= threshold
                    param.mul_(mask)
                    pruned_count += (~mask).sum().item()
        return {"pruned_count": pruned_count}

    def get_evolvable_params(self) -> Dict[str, Any]:
        """Exposes evolvable hyperparameters."""
        return {
            "hebbian_rate": self.hebbian_rate,
            "lateral_coeff": self.lateral_coeff.item()
        }
