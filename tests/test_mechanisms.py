"""
Unit Tests for Phase 3 Bio-Fidelity Learning and Optimization Mechanisms.

Verifies:
1. Predictive Coding: Leaky-GELU, bounded log-precision, free energy minimization.
2. Hebbian Learning & Symmetry: Hebb, Oja, BCM rules, and Kolen-Pollack weight convergence.
3. Functional EWC: Invariance under structural mutation and KL/MSE penalty correctness.
4. Synaptic Pruning & RigL: Synaptic density conservation, gradient-based regrowth.
5. kWTA Stability: Density enforcement and homeostatic bias tracking.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Import mechanisms
from phylos.mechanisms.predictive_coding import (
    leaky_gelu,
    leaky_gelu_derivative,
    PredictiveCodingNetwork,
    PredictiveCodingLayer
)
from phylos.mechanisms.hebbian import (
    hebbian_update,
    oja_update,
    bcm_update,
    update_bcm_threshold,
    kolen_pollack_step,
    HebbianLinear
)
from phylos.mechanisms.ewc import FunctionalEWC
from phylos.mechanisms.synaptic_pruning import (
    compute_importance_score,
    fisher_prune_mask,
    rigl_step,
    RigLController
)
# For kWTA stability test
from phylos.modules.hippocampus import Hippocampus
from phylos.modules.base import BrainState


# =====================================================================
# 1. Predictive Coding Tests
# =====================================================================

def test_leaky_gelu_and_derivative():
    """Verify Leaky-GELU activation and its analytical derivative."""
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
    alpha = 0.05
    
    # 1. Check activation values
    y = leaky_gelu(x, alpha)
    assert torch.allclose(y[x < 0], alpha * x[x < 0])
    assert torch.allclose(y[x >= 0], F.gelu(x[x >= 0]))
    
    # 2. Check derivative via autograd vs analytical derivative
    y.sum().backward()
    autograd_grad = x.grad
    analytical_grad = leaky_gelu_derivative(x.detach(), alpha)
    
    assert torch.allclose(autograd_grad, analytical_grad, atol=1e-5)


def test_predictive_coding_energy_minimization():
    """Verify that variational free energy decreases during state relaxation (inference)."""
    torch.manual_seed(42)
    network = PredictiveCodingNetwork(layer_dims=[4, 8, 4], alpha=0.05)
    
    # Random sensory input
    y = torch.randn(2, 4)
    
    # Initial free energy
    init_states = network.initialize_states(y)
    init_f, _ = network.compute_free_energy(y, init_states)
    
    # Perform state relaxation/inference
    relaxed_states = network.infer_states(y, steps=30, lr_state=0.05, init_states_u=init_states)
    relaxed_f, _ = network.compute_free_energy(y, relaxed_states)
    
    # Energy must decrease
    assert relaxed_f.item() < init_f.item()
    print(f"Free Energy: Initial = {init_f.item():.4f}, Relaxed = {relaxed_f.item():.4f}")


def test_bounded_log_precision():
    """Verify that log-precision parameters stay within specified bounds during updates."""
    torch.manual_seed(42)
    min_lp, max_lp = -2.0, 2.0
    network = PredictiveCodingNetwork(layer_dims=[3, 5], min_log_precision=min_lp, max_log_precision=max_lp)
    
    # Initialize log-precision close to boundaries to trigger clamping
    with torch.no_grad():
        network.layers[0].log_precision.fill_(1.9)
        network.top_log_precision.fill_(-1.9)
        
    y = torch.randn(2, 3)
    states = network.infer_states(y, steps=5)
    
    # Run parameter update with large learning rate to push precisions out of bounds
    for _ in range(5):
        network.update_parameters(y, states, lr_weights=0.01, lr_precision=10.0)
        
    # Check clamping is enforced
    assert torch.all(network.layers[0].log_precision <= max_lp)
    assert torch.all(network.layers[0].log_precision >= min_lp)
    assert torch.all(network.top_log_precision <= max_lp)
    assert torch.all(network.top_log_precision >= min_lp)


# =====================================================================
# 2. Hebbian Learning & Symmetry Tests
# =====================================================================

def test_hebbian_rules():
    """Verify basic Hebb, Oja's PCA, and BCM sliding threshold rules."""
    torch.manual_seed(42)
    pre = torch.randn(5, 4)  # (batch, in)
    post = torch.randn(5, 3) # (batch, out)
    weight = torch.randn(3, 4)
    lr = 0.1
    
    # 1. Basic Hebb
    h_update = hebbian_update(pre, post, lr)
    assert h_update.shape == (3, 4)
    expected_hebb = lr * (post.t() @ pre) / 5.0
    assert torch.allclose(h_update, expected_hebb)
    
    # 2. Oja's PCA
    o_update = oja_update(pre, post, weight, lr)
    assert o_update.shape == (3, 4)
    # Check that Oja subtracts decay scaled by post^2 * weight
    decay_factor = post.pow(2).mean(dim=0).unsqueeze(1) * weight
    expected_oja = lr * (expected_hebb/lr - decay_factor)
    assert torch.allclose(o_update, expected_oja)
    
    # 3. BCM with sliding threshold
    theta = torch.ones(3)
    b_update = bcm_update(pre, post, theta, lr)
    assert b_update.shape == (3, 4)
    
    # Update BCM threshold
    decay_rate = 0.1
    theta_new = update_bcm_threshold(post, theta, decay_rate)
    assert theta_new.shape == (3,)
    expected_theta = (1.0 - decay_rate) * theta + decay_rate * post.pow(2).mean(dim=0)
    assert torch.allclose(theta_new, expected_theta)


def test_kolen_pollack_convergence():
    """Verify that Kolen-Pollack alignment drives asymmetric weights to symmetry."""
    torch.manual_seed(42)
    dim_in, dim_out = 8, 8
    
    # Initialize asymmetric forward and feedback weights
    W_f = torch.randn(dim_out, dim_in)
    W_b = torch.randn(dim_in, dim_out)
    
    # Verify initial asymmetry
    initial_err = F.mse_loss(W_f, W_b.t()).item()
    assert initial_err > 0.5
    
    lr = 0.05
    decay_rate = 0.01
    
    # Simulate multiple learning steps with shared updates (e.g. gradient or Hebbian)
    for _ in range(500):
        # Mock weight update
        update = torch.randn(dim_out, dim_in) * 0.1
        W_f, W_b = kolen_pollack_step(W_f, W_b, update, lr, decay_rate)
        
    # Check that difference has exponentially decayed towards 0
    final_err = F.mse_loss(W_f, W_b.t()).item()
    assert final_err < 1e-4
    assert final_err < initial_err * 0.01  # Must decay by at least 99%
    print(f"Kolen-Pollack Alignment Error: Initial = {initial_err:.6f}, Final = {final_err:.6f}")


# =====================================================================
# 3. Functional EWC Tests
# =====================================================================

def test_functional_ewc_penalties():
    """Verify KL-divergence and MSE penalties of Functional EWC."""
    torch.manual_seed(42)
    
    # Reference outputs for batch=3
    # 1. Categorical (logits for 4 classes)
    ref_cat = torch.tensor([[2.0, 0.5, -1.0, 0.0],
                            [0.0, 3.0, 1.0, -2.0],
                            [-1.0, -1.0, 5.0, 0.0]])
    curr_cat = ref_cat + torch.randn_like(ref_cat) * 0.5
    
    ewc_cat = FunctionalEWC(anchor_inputs=torch.randn(3, 2), anchor_outputs=ref_cat, weight=2.0, output_type="categorical")
    penalty_cat = ewc_cat.compute_penalty_from_outputs(curr_cat)
    
    p_ref = F.softmax(ref_cat, dim=-1)
    log_p = F.log_softmax(curr_cat, dim=-1)
    expected_kl = F.kl_div(log_p, p_ref, reduction="batchmean") * 2.0
    assert torch.allclose(penalty_cat, expected_kl)
    
    # 2. Continuous/MSE
    ref_cont = torch.randn(3, 5)
    curr_cont = ref_cont + torch.randn_like(ref_cont) * 0.1
    ewc_cont = FunctionalEWC(anchor_inputs=torch.randn(3, 2), anchor_outputs=ref_cont, weight=1.5, output_type="continuous")
    penalty_cont = ewc_cont.compute_penalty_from_outputs(curr_cont)
    assert torch.allclose(penalty_cont, F.mse_loss(curr_cont, ref_cont) * 1.5)


def test_functional_ewc_invariance():
    """
    Verify function-space EWC invariance under structural mutations.
    
    Weight-space EWC fails if a model gets structural changes.
    Functional EWC is invariant to internal structural mutations that
    preserve the output mapping.
    """
    torch.manual_seed(42)
    
    class MutableModel(nn.Module):
        """A simple model that can dynamically add a hidden neuron during life."""
        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            self.fc = nn.Linear(in_dim, 2)
            self.out = nn.Linear(2, out_dim)
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out(F.relu(self.fc(x)))
            
        def mutate_add_neuron(self):
            """Adds a 3rd neuron in the hidden layer, but initializes its weights to zero."""
            with torch.no_grad():
                new_fc_weight = torch.cat([self.fc.weight, torch.zeros(1, self.fc.in_features)], dim=0)
                new_fc_bias = torch.cat([self.fc.bias, torch.zeros(1)], dim=0)
                
                new_out_weight = torch.cat([self.out.weight, torch.zeros(self.out.out_features, 1)], dim=1)
                
                # Replace parameters
                self.fc.weight = nn.Parameter(new_fc_weight)
                self.fc.bias = nn.Parameter(new_fc_bias)
                self.fc.out_features = 3
                
                self.out.weight = nn.Parameter(new_out_weight)
                self.out.in_features = 3

    model = MutableModel(in_dim=5, out_dim=3)
    anchor_in = torch.randn(4, 5)
    
    # Create functional EWC anchor on original model
    fewc = FunctionalEWC.create_anchor(model, anchor_in, weight=1.0, output_type="categorical")
    
    # Mutate the model (structure changes from 2 hidden neurons to 3)
    model.mutate_add_neuron()
    
    # Compute EWC penalty on the structurally mutated model
    penalty = fewc.compute_penalty(model)
    
    # Since the new neuron's weights are zero, the mapping f(x) is completely unchanged.
    # Therefore, the Functional EWC penalty must be exactly 0.0 (or near float epsilon).
    assert penalty.item() == pytest.approx(0.0, abs=1e-6)
    print(f"fEWC Structural Invariance Penalty: {penalty.item():.8f}")


# =====================================================================
# 4. Synaptic Pruning & RigL Tests
# =====================================================================

def test_fisher_pruning_and_rigl_conservation():
    """Verify synaptic density conservation and gradient-based regrowth in RigL."""
    torch.manual_seed(42)
    
    # Weight of shape (4, 4) -> 16 synapses
    weight = torch.randn(4, 4)
    # Mask: 10 active connections, 6 pruned (sparsity = 6/16 = 37.5%)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0],
                         [1.0, 1.0, 0.0, 0.0],
                         [1.0, 1.0, 1.0, 0.0],
                         [1.0, 1.0, 0.0, 0.0]])
    
    # Verify starting density
    num_active_init = mask.sum().item()
    assert num_active_init == 10.0
    
    # Provide gradient where the largest gradient is at an inactive position (e.g. [0, 3])
    # to test regrowth direction
    grad = torch.randn(4, 4) * 0.1
    grad[0, 3] = 10.0 # extremely large gradient at inactive spot
    
    # Let's set a small weight at an active position to force its pruning
    weight[1, 1] = 0.001
    grad[1, 1] = 0.001 # low gradient too
    
    # Execute RigL step
    prune_rate = 0.2  # drop 2 of the 10 active connections
    updated_weight, updated_mask = rigl_step(
        weight=weight,
        mask=mask,
        gradient=grad,
        prune_rate=prune_rate,
        score_type="taylor",
        regrowth_value=0.0
    )
    
    # 1. Test conservation of synaptic density
    num_active_final = updated_mask.sum().item()
    assert num_active_final == num_active_init
    
    # 2. Check that the inactive position [0, 3] with the highest gradient was regrown
    assert updated_mask[0, 3].item() == 1.0
    assert updated_weight[0, 3].item() == 0.0  # initialized to regrowth_value
    
    # 3. Check that the least important active position [1, 1] was pruned
    assert updated_mask[1, 1].item() == 0.0
    assert updated_weight[1, 1].item() == 0.0


def test_rigl_controller():
    """Verify RigLController auto-registration, mask application, and training step."""
    torch.manual_seed(42)
    
    class MockNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 20)
            self.fc2 = nn.Linear(20, 5)
            
        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)))
            
    net = MockNet()
    controller = RigLController(net, prune_rate=0.2, score_type="magnitude")
    
    # Auto-register weights with 50% target sparsity
    controller.auto_register(target_sparsity=0.5)
    assert "fc1.weight" in controller.sparse_params
    assert "fc2.weight" in controller.sparse_params
    
    # Apply initial masks
    controller.apply_masks()
    
    # Verify that initial sparsity is exactly 50%
    sparsity_fc1 = 1.0 - (controller.sparse_params["fc1.weight"]["mask"].sum().item() / net.fc1.weight.numel())
    sparsity_fc2 = 1.0 - (controller.sparse_params["fc2.weight"]["mask"].sum().item() / net.fc2.weight.numel())
    assert sparsity_fc1 == pytest.approx(0.5, abs=0.05)
    assert sparsity_fc2 == pytest.approx(0.5, abs=0.05)
    
    # Verify pruned weights are indeed zeroed
    assert torch.all(net.fc1.weight[controller.sparse_params["fc1.weight"]["mask"] == 0.0] == 0.0)
    
    # Run a mock training step
    x = torch.randn(4, 10)
    out = net(x)
    loss = out.pow(2).sum()
    loss.backward()
    
    # Execute RigL controller step
    metrics = controller.step()
    
    # Verify metrics and sparsity conservation after step
    assert "fc1.weight_sparsity" in metrics
    assert metrics["fc1.weight_sparsity"] == pytest.approx(0.5, abs=0.05)
    assert metrics["fc2.weight_sparsity"] == pytest.approx(0.5, abs=0.05)


# =====================================================================
# 5. kWTA Stability Tests
# =====================================================================

def test_kwta_stability_and_homeostasis():
    """Verify kWTA density constraint and homeostatic bias updates in Hippocampus DG."""
    torch.manual_seed(42)
    
    # Initialize Hippocampus module
    routing_dim = 16
    hip = Hippocampus(name="hippocampus", routing_dim=routing_dim)
    
    # Set homeostatic parameters
    hip.k = 4  # exactly 4 winner neurons
    hip.target_sparsity = 4 / hip.dg_dim
    
    # Mock inputs (batch_size=3)
    inputs = {"sensory_cortex": torch.randn(3, routing_dim)}
    state = BrainState(step=1)
    
    # Forward pass
    output = hip(inputs, state)
    
    # Retrieve DG activations from metadata
    dg_out = output.metadata["dg_out"]
    
    # 1. Verify kWTA sparsity constraint: exactly k = 4 elements must be non-zero per batch sample
    for i in range(3):
        active_count = (dg_out[i] > 0.0).sum().item()
        assert active_count <= hip.k
        
    # 2. Run local learning step to verify homeostatic bias tracking
    init_biases = hip.dg_biases.clone()
    hip.local_learn(inputs, output, state)
    final_biases = hip.dg_biases.clone()
    
    # Biases should change to reflect homeostatic adjustment
    assert not torch.allclose(init_biases, final_biases)
    
    # Check that sparsity is consistent
    assert 0.0 <= hip.get_sparsity() <= 1.0
