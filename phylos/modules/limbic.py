import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from phylos.modules.base import BrainModule, ModuleOutput, BrainState

class LimbicSystem(BrainModule):
    """
    Limbic System module containing:
    1. Hypothalamus: tracks internal homeostatic drive variables (hunger, energy, safety).
    2. Amygdala: computes threat/valuation estimates from sensory/routed inputs.
    3. Nucleus Accumbens (NAcc): computes Dopaminergic Reward Prediction Error (RPE).
    """
    def __init__(self, name: str, routing_dim: int = 64, drive_count: int = 3, learning_rate: float = 1e-3):
        super().__init__(name)
        self.routing_dim = routing_dim
        self.drive_count = drive_count
        self.learning_rate = learning_rate
        
        # Hypothalamus
        # Tracks hunger (0), energy (1), safety (2)
        # Drive representation projection
        self.drive_proj = nn.Linear(drive_count, routing_dim)
        
        # Amygdala
        # Valuation tagging: projects combined inputs to valence (positive, negative/threat)
        self.valence_net = nn.Sequential(
            nn.Linear(routing_dim, routing_dim // 2),
            nn.ReLU(),
            nn.Linear(routing_dim // 2, 2)
        )
        self.valence_proj = nn.Linear(2, routing_dim)
        
        # Nucleus Accumbens
        # Value network: estimates expected value of the current state
        self.value_net = nn.Sequential(
            nn.Linear(routing_dim, routing_dim // 2),
            nn.ReLU(),
            nn.Linear(routing_dim // 2, 1)
        )
        self.rpe_proj = nn.Linear(1, routing_dim)
        
        # State buffers for drives (hunger, energy, safety) and previous value
        self.register_buffer("drives", torch.tensor([0.5, 0.5, 0.5]))
        self.prev_value = None
        self.prev_combined_inputs = None
        self._last_activations = None
        
        # Local optimizer for internal parameters
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, inputs: Dict[str, torch.Tensor], state: BrainState) -> ModuleOutput:
        device = next(self.parameters()).device
        batch_size = next(iter(inputs.values())).shape[0] if inputs else 1
        
        # 1. Combine inputs matching routing_dim
        tensors = []
        for k, v in inputs.items():
            if v.shape[-1] == self.routing_dim:
                tensors.append(v.to(device))
        if tensors:
            combined_inputs = torch.stack(tensors, dim=0).sum(dim=0)
        else:
            combined_inputs = torch.zeros((batch_size, self.routing_dim), device=device)
            
        # Save combined inputs for local TD learning
        self.prev_combined_inputs = combined_inputs.detach()
            
        # 2. Hypothalamus: Update & Project homeostatic drives
        reward = state.metadata.get("reward", 0.0)
        
        # Hunger delta: positive means hunger increases, negative means food eaten
        hunger_delta = state.metadata.get("hunger_delta", 0.01)
        # Energy delta: negative means energy spent, positive means resource eaten
        energy_delta = state.metadata.get("energy_delta", -0.005)
        # Predator distance: small means threat
        predator_dist = state.metadata.get("predator_distance", 10.0)
        
        with torch.no_grad():
            if self.drives.shape[0] != batch_size or len(self.drives.shape) == 1:
                # Initialize drives for the batch (hunger=0.2, energy=0.8, safety=1.0)
                self.drives = torch.tensor([0.2, 0.8, 1.0], device=device).unsqueeze(0).repeat(batch_size, 1)
            
            # Update drives batch-wise
            self.drives[:, 0] = torch.clamp(self.drives[:, 0] + hunger_delta, 0.0, 1.0)
            self.drives[:, 1] = torch.clamp(self.drives[:, 1] + energy_delta, 0.0, 1.0)
            safety_val = torch.clamp(torch.tensor(predator_dist / 10.0, device=device), 0.0, 1.0)
            self.drives[:, 2] = safety_val
            
        drive_repr = self.drive_proj(self.drives)
        
        # 3. Amygdala: compute threat and positive valence
        # Output shape: [Batch x 2] (index 0: positive valence, index 1: negative/threat)
        valence = self.valence_net(combined_inputs)
        valence_repr = self.valence_proj(valence)
        
        # 4. Nucleus Accumbens: value estimation and RPE
        value = self.value_net(combined_inputs)
        
        # Compute Reward Prediction Error (RPE)
        gamma = 0.99
        reward_t = torch.tensor(reward, dtype=torch.float32, device=device).expand(batch_size, 1)
        
        if self.prev_value is not None and self.prev_value.shape[0] == batch_size:
            rpe = reward_t + gamma * value.detach() - self.prev_value
        else:
            rpe = reward_t - value.detach()
            
        self.prev_value = value.detach()
        rpe_repr = self.rpe_proj(rpe)
        
        # 5. Combine activations
        activations = torch.tanh(drive_repr + valence_repr + rpe_repr)
        self._last_activations = activations.detach()
        
        return ModuleOutput(
            activations=activations,
            predictions=value,
            errors=rpe,
            sparsity=self.get_sparsity(),
            metadata={
                "drives": self.drives.detach(),
                "valence": valence.detach(),
                "value": value.detach()
            }
        )

    def local_learn(self, inputs: Dict[str, torch.Tensor], outputs: ModuleOutput, state: BrainState) -> Dict[str, Any]:
        device = next(self.parameters()).device
        value = outputs.predictions
        rpe = outputs.errors
        
        if value is None or rpe is None:
            return {}
            
        batch_size = value.shape[0]
        reward = state.metadata.get("reward", 0.0)
        reward_t = torch.tensor(reward, dtype=torch.float32, device=device).expand(batch_size, 1)
        
        # Target valence: positive valence matches reward, threat matches predator presence
        predator_dist = state.metadata.get("predator_distance", 10.0)
        threat_target = 1.0 - torch.clamp(torch.tensor(predator_dist / 5.0, device=device), 0.0, 1.0)
        threat_t = threat_target.expand(batch_size, 1)
        target_valence = torch.cat([reward_t, threat_t], dim=-1)
        
        # Re-compute combining inputs
        tensors = []
        for k, v in inputs.items():
            if v.shape[-1] == self.routing_dim:
                tensors.append(v.detach().to(device))
        if tensors:
            combined_inputs = torch.stack(tensors, dim=0).sum(dim=0)
        else:
            combined_inputs = torch.zeros((batch_size, self.routing_dim), device=device)
            
        # Semi-gradient Temporal Difference learning for the Critic (NAcc value network)
        gamma = 0.99
        if self.prev_combined_inputs is not None and self.prev_combined_inputs.shape[0] == batch_size:
            val_est_prev = self.value_net(self.prev_combined_inputs)
            val_est_curr = self.value_net(combined_inputs)
            target = reward_t + gamma * val_est_curr.detach()
            loss_critic = nn.MSELoss()(val_est_prev, target)
        else:
            val_est_curr = self.value_net(combined_inputs)
            loss_critic = nn.MSELoss()(val_est_curr, reward_t)
            
        # Amygdala valence prediction loss
        val_pred = self.valence_net(combined_inputs)
        loss_valence = nn.MSELoss()(val_pred, target_valence)
        
        loss = loss_critic + loss_valence
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {
            "limbic_loss": loss.item(),
            "critic_loss": loss_critic.item(),
            "valence_loss": loss_valence.item(),
            "mean_rpe": rpe.mean().item()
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
            "drive_count": self.drive_count,
            "learning_rate": self.learning_rate
        }
