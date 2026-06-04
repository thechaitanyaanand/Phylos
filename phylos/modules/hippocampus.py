import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, List
from phylos.modules.base import BrainModule, ModuleOutput, BrainState
from phylos.core.genome import PhylosGenome

class Hippocampus(BrainModule):
    """
    Hippocampus Module modeling rapid episodic memory storage and retrieval:
    - Dentate Gyrus (DG): Performs sparse coding via kWTA with homeostatic bias tracking
      to maintain constant activation density (1-4% active neurons).
    - CA3: Autoassociative Modern Hopfield Network (MHN) using continuous energy and
      softmax retrieval dynamics to recall complete stored patterns from partial cues.
    - CA1: Comparator comparing CA3 recalls to sensory input, computing novelty signals,
      and managing replay buffer hooks for offline memory consolidation.
    """
    def __init__(self, name: str, routing_dim: int, genome: Optional[PhylosGenome] = None):
        super().__init__(name)
        self.routing_dim = routing_dim
        
        # Load genome hyperparams
        if genome is None:
            genome = PhylosGenome()
            
        self.k = genome.hippocampus_sparsity_k
        self.memory_size = genome.hippocampus_memory_size
        self.target_sparsity = genome.target_sparsity
        
        # Define DG dimension (ensure it allows target sparsity)
        # e.g., if k = 15, target_sparsity = 0.03, then dg_dim = 15 / 0.03 = 500
        self.dg_dim = max(128, int(self.k / self.target_sparsity))
        self.ca3_dim = self.dg_dim  # CA3 autoassociative memory dimension matches DG
        
        # 1. DG Sparse Projection
        self.dg_proj = nn.Linear(routing_dim, self.dg_dim)
        
        # DG Homeostatic Biases and Running Activity
        self.register_buffer("dg_biases", torch.zeros(self.dg_dim))
        self.register_buffer("dg_running_act", torch.ones(self.dg_dim) * self.target_sparsity)
        self.homeostatic_eta = 0.01  # Decay rate for running activity tracking
        self.homeostatic_beta = 0.05  # Bias correction rate
        
        # 2. CA3 Modern Hopfield Network (Memory buffer of stored states)
        self.register_buffer("memory_buffer", torch.zeros(self.memory_size, self.ca3_dim))
        self.memory_ptr = 0
        self.num_retrieval_steps = 3
        # Hopfield inverse temperature parameter
        self.beta = nn.Parameter(torch.tensor(1.0 / np.sqrt(self.ca3_dim)))
        
        # 3. CA1 Comparator and Gating Projection
        self.ca3_to_ca1 = nn.Linear(self.ca3_dim, routing_dim)
        
        # 4. Replay Buffer Hook list
        self.replay_buffer: List[Dict[str, Any]] = []
        self.max_replay_buffer_size = 5000
        
        # Performance/diagnostic trackers
        self.last_sparsity = 0.0
        self._last_states = {}

    def _apply_top_k(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Applies k-Winners-Take-All (kWTA) sparsity constraint on DG activations."""
        if k >= x.shape[-1]:
            return x
        topk_vals, _ = torch.topk(x, k, dim=-1)
        kth_val = topk_vals[:, -1:]  # [Batch, 1]
        mask = (x >= kth_val).to(x.dtype)
        return x * mask

    def add_experience(self, entry: Dict[str, Any]) -> None:
        """Adds a transition/memory entry to the offline replay buffer."""
        self.replay_buffer.append(entry)
        if len(self.replay_buffer) > self.max_replay_buffer_size:
            self.replay_buffer.pop(0)

    def sample_replay(self, batch_size: int) -> List[Dict[str, Any]]:
        """Samples a batch of experiences from the replay buffer."""
        if not self.replay_buffer:
            return []
        indices = np.random.choice(len(self.replay_buffer), min(batch_size, len(self.replay_buffer)), replace=False)
        return [self.replay_buffer[i] for i in indices]

    def forward(self, inputs: Dict[str, torch.Tensor], state: BrainState) -> ModuleOutput:
        """
        Runs the Hippocampus forward pass:
        1. Combine routed inputs.
        2. Sparse project through DG with homeostatic kWTA.
        3. Retrieve pattern from CA3 Hopfield Network via softmax retrieval dynamics.
        4. Compare memory recall with current sensory representation in CA1.
        """
        device = next(self.parameters()).device
        
        # Gather and combine inputs
        if inputs:
            batch_size = next(iter(inputs.values())).shape[0]
            processed_tensors = [v.to(device) for v in inputs.values()]
            inputs_combined = torch.stack(processed_tensors, dim=0).sum(dim=0)
        else:
            batch_size = 1
            inputs_combined = torch.zeros((batch_size, self.routing_dim), device=device)
            
        # Identify sensory input for the CA1 comparator
        sensory_in = inputs.get("sensory_cortex")
        if sensory_in is None:
            sensory_in = inputs_combined
        sensory_in = sensory_in.to(device)
        
        # 1. DG Gating with Homeostatic Bias Subtraction
        dg_input = self.dg_proj(inputs_combined)
        dg_gated = dg_input - self.dg_biases.unsqueeze(0)
        dg_out = self._apply_top_k(nn.functional.relu(dg_gated), self.k)
        
        # 2. CA3 Continuous Modern Hopfield Network Retrieval Dynamics
        # Start retrieval query from DG representation
        xi = dg_out
        
        # Standard Hopfield softmax retrieval pass
        for _ in range(self.num_retrieval_steps):
            # Compute dot product similarities with stored memory templates
            # [Batch x memory_size]
            logits = self.beta * torch.matmul(xi, self.memory_buffer.T)
            # Softmax retrieval probabilities over templates
            attn_weights = torch.softmax(logits, dim=-1)
            # Retrieve pattern by weighted average of stored memories
            xi = torch.matmul(attn_weights, self.memory_buffer)
            
        ca3_recall = xi
        
        # 3. CA1 Comparator: Compare recalled pattern to sensory input
        recalled_sensory = self.ca3_to_ca1(ca3_recall)
        novelty_error = sensory_in - recalled_sensory
        
        # Measure activation sparsity in Dentate Gyrus
        sparsity = (dg_out == 0.0).float().mean().item()
        self.last_sparsity = sparsity
        
        # Cache current forward pass states for the local learning step
        self._last_states = {
            "dg_out": dg_out.detach(),
            "ca3_recall": ca3_recall.detach(),
            "sensory_in": sensory_in.detach(),
            "novelty_error": novelty_error.detach(),
            "recalled_sensory": recalled_sensory.detach()
        }
        
        return ModuleOutput(
            activations=recalled_sensory,  # Gated memory output projected to routing dim
            predictions=recalled_sensory,  # Generative prediction (recalled experience)
            errors=novelty_error,          # Mismatch/Novelty error
            sparsity=sparsity,
            metadata={
                "dg_out": dg_out,
                "ca3_recall": ca3_recall,
                "novelty_score": torch.mean(novelty_error ** 2, dim=-1)
            }
        )

    def local_learn(self, inputs: Dict[str, torch.Tensor], outputs: ModuleOutput, state: BrainState) -> Dict[str, Any]:
        """
        Executes local learning rules for Hippocampus:
        1. Store the current pattern into CA3's autoassociative Hopfield memory.
        2. Adjust homeostatic kWTA thresholds in DG.
        3. Hook the experience to the offline replay buffer.
        """
        if not self._last_states:
            return {}
            
        dg_out = self._last_states["dg_out"]
        ca3_recall = self._last_states["ca3_recall"]
        sensory_in = self._last_states["sensory_in"]
        novelty_error = self._last_states["novelty_error"]
        recalled_sensory = self._last_states["recalled_sensory"]
        
        batch_size = dg_out.shape[0]
        
        # 1. Update CA3 Autoassociative Hopfield Memory Buffer (Circular queue)
        with torch.no_grad():
            for i in range(batch_size):
                self.memory_buffer[self.memory_ptr] = dg_out[i]
                self.memory_ptr = (self.memory_ptr + 1) % self.memory_size
                
        # 2. Update DG homeostatic running activity and bias thresholds
        with torch.no_grad():
            batch_mean_act = dg_out.mean(dim=0)
            # Update exponential running average
            self.dg_running_act.mul_(1.0 - self.homeostatic_eta).add_(batch_mean_act * self.homeostatic_eta)
            # Adjust biases to drive unit activity to target sparsity
            self.dg_biases.add_((self.dg_running_act - self.target_sparsity) * self.homeostatic_beta)
            
        # 3. Cache experience entry to the replay buffer
        for i in range(batch_size):
            entry = {
                "sensory_in": sensory_in[i].cpu(),
                "recalled_sensory": recalled_sensory[i].cpu(),
                "ca3_recall": ca3_recall[i].cpu(),
                "novelty_error": novelty_error[i].cpu(),
                "step": state.step
            }
            self.add_experience(entry)
            
        # Compute mean novelty score (MSE)
        novelty_mse = torch.mean(novelty_error ** 2).item()
        
        return {
            "novelty_mse": novelty_mse,
            "memory_ptr": self.memory_ptr,
            "dg_bias_mean": self.dg_biases.mean().item(),
            "dg_running_act_mean": self.dg_running_act.mean().item(),
            "replay_buffer_size": len(self.replay_buffer)
        }

    def get_sparsity(self) -> float:
        """Returns the measured sparsity of DG activation."""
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
            "k": self.k,
            "memory_size": self.memory_size,
            "target_sparsity": self.target_sparsity
        }
