import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from phylos.modules.base import BrainModule, ModuleOutput, BrainState

class Cerebellum(BrainModule):
    """
    Cerebellum module containing:
    1. Granule Cells: sparse projection expansion of routed inputs.
    2. Purkinje Cells: learned next-state / motor prediction mapping.
    3. Climbing Fibers: error computed as actual vs predicted sensory feedback.
    """
    def __init__(self, name: str, routing_dim: int = 64, expansion_factor: int = 8, learning_rate: float = 1e-3):
        super().__init__(name)
        self.routing_dim = routing_dim
        self.expansion_factor = expansion_factor
        self.learning_rate = learning_rate
        
        # Granule cells layer (sparse expansion)
        self.granule_layer = nn.Linear(routing_dim, routing_dim * expansion_factor)
        
        # Purkinje cells layer (state-motor prediction)
        self.purkinje_layer = nn.Linear(routing_dim * expansion_factor, routing_dim)
        
        self._last_activations = None
        self._last_granule = None
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, inputs: Dict[str, torch.Tensor], state: BrainState) -> ModuleOutput:
        device = next(self.parameters()).device
        batch_size = next(iter(inputs.values())).shape[0] if inputs else 1
        
        # Combine routed inputs matching routing_dim
        tensors = []
        for k, v in inputs.items():
            if v.shape[-1] == self.routing_dim:
                tensors.append(v.to(device))
        if tensors:
            combined_inputs = torch.stack(tensors, dim=0).sum(dim=0)
        else:
            combined_inputs = torch.zeros((batch_size, self.routing_dim), device=device)
            
        # 1. Granule Cells: Sparse projection expansion
        granule_act = torch.relu(self.granule_layer(combined_inputs))
        
        # Enforce kWTA sparsity (keep top 10% activations)
        k = max(1, int(granule_act.shape[-1] * 0.1))
        topk_vals, topk_idx = torch.topk(granule_act, k, dim=-1)
        sparse_granule = torch.zeros_like(granule_act)
        sparse_granule.scatter_(-1, topk_idx, topk_vals)
        self._last_granule = sparse_granule.detach()
        
        # 2. Purkinje Cells: learned next-state prediction
        predicted_feedback = torch.tanh(self.purkinje_layer(sparse_granule))
        
        # 3. Climbing Fibers: error calculation
        actual_feedback = inputs.get("sensory_cortex", None)
        if actual_feedback is None:
            # Fallback to other sources or zero
            actual_feedback = torch.zeros_like(predicted_feedback)
        else:
            actual_feedback = actual_feedback.to(device)
            
        climbing_error = actual_feedback - predicted_feedback
        
        activations = predicted_feedback
        self._last_activations = activations.detach()
        
        return ModuleOutput(
            activations=activations,
            predictions=predicted_feedback,
            errors=climbing_error,
            sparsity=self.get_sparsity(),
            metadata={
                "sparse_granule": sparse_granule.detach(),
                "climbing_error": climbing_error.detach()
            }
        )

    def local_learn(self, inputs: Dict[str, torch.Tensor], outputs: ModuleOutput, state: BrainState) -> Dict[str, Any]:
        device = next(self.parameters()).device
        climbing_error = outputs.errors
        
        if climbing_error is None:
            return {}
            
        batch_size = climbing_error.shape[0]
        tensors = []
        for k, v in inputs.items():
            if v.shape[-1] == self.routing_dim:
                tensors.append(v.detach().to(device))
        if tensors:
            combined_inputs = torch.stack(tensors, dim=0).sum(dim=0)
        else:
            combined_inputs = torch.zeros((batch_size, self.routing_dim), device=device)
            
        granule_act = torch.relu(self.granule_layer(combined_inputs))
        k = max(1, int(granule_act.shape[-1] * 0.1))
        topk_vals, topk_idx = torch.topk(granule_act, k, dim=-1)
        sparse_granule = torch.zeros_like(granule_act)
        sparse_granule.scatter_(-1, topk_idx, topk_vals)
        
        predicted_feedback = torch.tanh(self.purkinje_layer(sparse_granule))
        
        actual_feedback = inputs.get("sensory_cortex", None)
        if actual_feedback is None:
            actual_feedback = torch.zeros_like(predicted_feedback)
        else:
            actual_feedback = actual_feedback.detach().to(device)
            
        loss = nn.MSELoss()(predicted_feedback, actual_feedback)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {
            "cerebellum_loss": loss.item(),
            "climbing_error_norm": torch.norm(climbing_error, p=2).item()
        }

    def get_sparsity(self) -> float:
        if self._last_granule is not None:
            with torch.no_grad():
                near_zero = (self._last_granule == 0.0).float()
                return near_zero.mean().item()
        return 0.0

    def prune_synapses(self, threshold: float) -> Dict[str, int]:
        pruned_count = 0
        with torch.no_grad():
            for name, param in self.named_parameters():
                if 'weight' in name:
                    mask = (torch.abs(param) >= threshold).float()
                    param.mul_(mask)
                    pruned_count += (mask == 0).sum().item()
        return {"pruned_count": pruned_count}

    def get_evolvable_params(self) -> Dict[str, Any]:
        return {
            "expansion_factor": self.expansion_factor,
            "learning_rate": self.learning_rate
        }
