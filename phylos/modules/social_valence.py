import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from phylos.modules.base import BrainModule, ModuleOutput, BrainState

class SocialValence(BrainModule):
    """
    SocialValence module:
    Emits social alignment signals (cooperation vs conflict/competition)
    to regulate interaction with other agents.
    """
    def __init__(self, name: str, routing_dim: int = 64, learning_rate: float = 1e-3):
        super().__init__(name)
        self.routing_dim = routing_dim
        self.learning_rate = learning_rate
        
        # Social alignment network (cooperation and conflict dimensions)
        self.social_net = nn.Sequential(
            nn.Linear(routing_dim, routing_dim // 2),
            nn.ReLU(),
            nn.Linear(routing_dim // 2, 2)
        )
        self.social_proj = nn.Linear(2, routing_dim)
        
        self._last_activations = None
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
            
        # Compute social valence alignment: [Batch x 2]
        # Dim 0: Cooperation alignment, Dim 1: Conflict alignment
        social_alignment = self.social_net(combined_inputs)
        
        # Project back to routing dimension
        activations = torch.tanh(self.social_proj(social_alignment))
        self._last_activations = activations.detach()
        
        return ModuleOutput(
            activations=activations,
            predictions=social_alignment,
            errors=None,
            sparsity=self.get_sparsity(),
            metadata={
                "social_alignment": social_alignment.detach()
            }
        )

    def local_learn(self, inputs: Dict[str, torch.Tensor], outputs: ModuleOutput, state: BrainState) -> Dict[str, Any]:
        device = next(self.parameters()).device
        social_alignment = outputs.predictions
        
        if social_alignment is None:
            return {}
            
        batch_size = social_alignment.shape[0]
        
        # Extract social feedback from metadata
        social_reward = state.metadata.get("social_reward", 0.0)
        competitor_present = state.metadata.get("competitor_present", 0.0)
        
        # Target alignment:
        # Cooperation (dim 0) target matches positive social reward
        # Conflict (dim 1) target matches competitor presence or negative social reward
        coop_target = torch.tensor(max(0.0, social_reward), device=device).expand(batch_size, 1)
        conflict_target = torch.tensor(max(competitor_present, -min(0.0, social_reward)), device=device).expand(batch_size, 1)
        target_alignment = torch.cat([coop_target, conflict_target], dim=-1)
        
        # Recompute locally for gradients
        tensors = []
        for k, v in inputs.items():
            if v.shape[-1] == self.routing_dim:
                tensors.append(v.detach().to(device))
        if tensors:
            combined_inputs = torch.stack(tensors, dim=0).sum(dim=0)
        else:
            combined_inputs = torch.zeros((batch_size, self.routing_dim), device=device)
            
        local_alignment = self.social_net(combined_inputs)
        loss = nn.MSELoss()(local_alignment, target_alignment)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {
            "social_valence_loss": loss.item(),
            "mean_cooperation": social_alignment[:, 0].mean().item(),
            "mean_conflict": social_alignment[:, 1].mean().item()
        }

    def get_sparsity(self) -> float:
        if self._last_activations is not None:
            with torch.no_grad():
                near_zero = (torch.abs(self._last_activations) < 1e-4).float()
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
            "learning_rate": self.learning_rate
        }
