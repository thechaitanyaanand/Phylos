import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from phylos.modules.base import BrainModule, ModuleOutput, BrainState

class BasalGanglia(BrainModule):
    """
    Basal Ganglia module containing:
    1. Striatum: direct (Go) and indirect (No-Go) pathway action value calculation.
    2. STN: Subthalamic Nucleus, computes a global stop signal under threat/high-risk conditions.
    3. GPi/SNr: gating and action selection via winner-take-all disinhibition competition.
    """
    def __init__(self, name: str, routing_dim: int = 64, action_dim: int = 11, learning_rate: float = 1e-3):
        super().__init__(name)
        self.routing_dim = routing_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        
        # Striatum pathways
        self.go_net = nn.Linear(routing_dim, action_dim)
        self.nogo_net = nn.Linear(routing_dim, action_dim)
        
        # Subthalamic Nucleus (STN) for global stop signal
        self.stn_net = nn.Linear(routing_dim, 1)
        
        # Extra projection to fill the routing dimension space
        self.extra_proj = nn.Linear(routing_dim, routing_dim)
        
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
            
        # 1. Striatum Go / No-Go action value computations
        q_go = self.go_net(combined_inputs)
        q_nogo = self.nogo_net(combined_inputs)
        
        # 2. STN Global Stop signal
        stn_activity = torch.sigmoid(self.stn_net(combined_inputs))
        
        # 3. GPi/SNr Winner-Take-All competition & disinhibition gating
        # Go promotes, No-Go inhibits, STN globally suppresses
        gated_actions = q_go - q_nogo - 2.0 * stn_activity
        
        # Construct full activations of size [Batch x routing_dim]
        # First 11 dimensions are the gated actions
        activations = torch.tanh(self.extra_proj(combined_inputs))
        activations = activations.clone()  # Avoid inplace operations issues
        activations[:, :self.action_dim] = gated_actions
        
        self._last_activations = activations.detach()
        
        return ModuleOutput(
            activations=activations,
            predictions=gated_actions,
            errors=stn_activity,
            sparsity=self.get_sparsity(),
            metadata={
                "q_go": q_go.detach(),
                "q_nogo": q_nogo.detach(),
                "stn_activity": stn_activity.detach(),
                "gated_actions": gated_actions.detach()
            }
        )

    def local_learn(self, inputs: Dict[str, torch.Tensor], outputs: ModuleOutput, state: BrainState) -> Dict[str, Any]:
        device = next(self.parameters()).device
        gated_actions = outputs.predictions
        
        if gated_actions is None:
            return {}
            
        batch_size = gated_actions.shape[0]
        
        # Get action from state metadata or default to argmax
        actions = state.metadata.get("action", None)
        if actions is None:
            actions = gated_actions.argmax(dim=-1)
        else:
            if not isinstance(actions, torch.Tensor):
                actions = torch.tensor(actions, dtype=torch.long, device=device)
            else:
                actions = actions.to(device).long()
                
        # Get RPE from Limbic System outputs (acting as Dopamine)
        rpe = state.metadata.get("rpe", None)
        if rpe is None:
            # Fallback to general reward
            rpe = state.metadata.get("reward", 0.0)
            
        if not isinstance(rpe, torch.Tensor):
            rpe = torch.tensor(rpe, dtype=torch.float32, device=device).expand(batch_size, 1)
        else:
            rpe = rpe.to(device).float().view(batch_size, 1)
            
        # Recompute locally for gradients
        tensors = []
        for k, v in inputs.items():
            if v.shape[-1] == self.routing_dim:
                tensors.append(v.detach().to(device))
        if tensors:
            combined_inputs = torch.stack(tensors, dim=0).sum(dim=0)
        else:
            combined_inputs = torch.zeros((batch_size, self.routing_dim), device=device)
            
        q_go = self.go_net(combined_inputs)
        q_nogo = self.nogo_net(combined_inputs)
        stn_activity = torch.sigmoid(self.stn_net(combined_inputs))
        local_gated = q_go - q_nogo - 2.0 * stn_activity
        
        # Policy gradient REINFORCE update
        log_probs = torch.log_softmax(local_gated, dim=-1)
        chosen_log_probs = log_probs.gather(dim=-1, index=actions.view(-1, 1)).squeeze(-1)
        
        # Minimize -RPE * log_prob (maximizing expected reward)
        loss_policy = - (rpe.squeeze(-1) * chosen_log_probs).mean()
        
        # Value regularization: Go pathway maps to positive RPE, No-Go pathway maps to negative RPE
        loss_go = nn.MSELoss()(q_go.gather(dim=-1, index=actions.view(-1, 1)), torch.clamp(rpe, min=0.0))
        loss_nogo = nn.MSELoss()(q_nogo.gather(dim=-1, index=actions.view(-1, 1)), torch.clamp(-rpe, min=0.0))
        
        loss = loss_policy + 0.1 * (loss_go + loss_nogo)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {
            "basal_ganglia_loss": loss.item(),
            "policy_loss": loss_policy.item(),
            "mean_gated_action_value": gated_actions.mean().item()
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
            "action_dim": self.action_dim,
            "learning_rate": self.learning_rate
        }
