import torch
import torch.nn as nn
from typing import Dict, Any, Tuple, Union
import numpy as np

class FeatureEncoder(nn.Module):
    """
    Encodes the environment's dictionary observation (patch + status)
    into a continuous, lower-dimensional feature space.
    """
    def __init__(self, patch_shape: Tuple[int, int, int] = (5, 11, 11), status_dim: int = 6, feature_dim: int = 64):
        super().__init__()
        self.patch_shape = patch_shape
        self.status_dim = status_dim
        self.feature_dim = feature_dim
        
        self.flat_patch_dim = patch_shape[0] * patch_shape[1] * patch_shape[2]
        
        # Simple MLP feature encoder
        self.net = nn.Sequential(
            nn.Linear(self.flat_patch_dim + status_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
            nn.ReLU()
        )

    def forward(self, patch: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patch: [Batch x Channels x Height x Width]
            status: [Batch x Status_Dim]
        Returns:
            [Batch x Feature_Dim] latent representations.
        """
        batch_size = patch.shape[0]
        flat_patch = patch.reshape(batch_size, -1)
        x = torch.cat([flat_patch, status], dim=1)
        return self.net(x)


class InverseDynamicsModel(nn.Module):
    """
    Predicts the action taken between state s_t and s_tp1,
    given their latent representations phi(s_t) and phi(s_tp1).
    """
    def __init__(self, feature_dim: int = 64, action_dim: int = 11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, phi_t: torch.Tensor, phi_tp1: torch.Tensor) -> torch.Tensor:
        """
        Args:
            phi_t: [Batch x Feature_Dim]
            phi_tp1: [Batch x Feature_Dim]
        Returns:
            [Batch x Action_Dim] action logits.
        """
        x = torch.cat([phi_t, phi_tp1], dim=1)
        return self.net(x)


class ForwardDynamicsModel(nn.Module):
    """
    Predicts the next state latent representation phi(s_tp1)
    given the current representation phi(s_t) and action a_t.
    """
    def __init__(self, feature_dim: int = 64, action_dim: int = 11, action_embed_dim: int = 16):
        super().__init__()
        self.action_embedding = nn.Embedding(action_dim, action_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim + action_embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, feature_dim)
        )

    def forward(self, phi_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Args:
            phi_t: [Batch x Feature_Dim]
            action: [Batch] long tensor of action indices.
        Returns:
            [Batch x Feature_Dim] predicted next features.
        """
        act_emb = self.action_embedding(action)
        x = torch.cat([phi_t, act_emb], dim=1)
        return self.net(x)


class IntrinsicCuriosityModule(nn.Module):
    """
    Intrinsic Curiosity Module (ICM) containing Forward and Inverse Dynamics models.
    Computes feature prediction error to serve as an intrinsic reward signal.
    """
    def __init__(
        self,
        patch_shape: Tuple[int, int, int] = (5, 11, 11),
        status_dim: int = 6,
        feature_dim: int = 64,
        action_dim: int = 11,
        eta: float = 0.5,
        forward_loss_weight: float = 0.8,
        lr: float = 1e-3
    ):
        super().__init__()
        self.eta = eta
        self.forward_loss_weight = forward_loss_weight
        
        self.encoder = FeatureEncoder(patch_shape, status_dim, feature_dim)
        self.inverse_model = InverseDynamicsModel(feature_dim, action_dim)
        self.forward_model = ForwardDynamicsModel(feature_dim, action_dim)
        
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def _prep_inputs(
        self,
        obs: Union[Dict[str, Any], Dict[str, torch.Tensor]],
        action: Union[int, np.ndarray, torch.Tensor],
        next_obs: Union[Dict[str, Any], Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepares raw observations and action inputs for Pytorch operations.
        Returns tensors with a batch dimension.
        """
        device = next(self.parameters()).device
        
        # Convert observations to Tensors and ensure batch dimension exists
        def to_tensor(val: Any) -> torch.Tensor:
            if isinstance(val, torch.Tensor):
                return val.to(device)
            return torch.tensor(val, dtype=torch.float32, device=device)

        patch_t = to_tensor(obs["patch"])
        status_t = to_tensor(obs["status"])
        next_patch_t = to_tensor(next_obs["patch"])
        next_status_t = to_tensor(next_obs["status"])

        if len(patch_t.shape) == 3:  # single obs [C, H, W]
            patch_t = patch_t.unsqueeze(0)
            status_t = status_t.unsqueeze(0)
        if len(next_patch_t.shape) == 3:
            next_patch_t = next_patch_t.unsqueeze(0)
            next_status_t = next_status_t.unsqueeze(0)

        # Action preparation
        if isinstance(action, torch.Tensor):
            action_t = action.to(device)
        elif isinstance(action, (int, np.integer)):
            action_t = torch.tensor([action], dtype=torch.long, device=device)
        else:
            action_t = torch.tensor(action, dtype=torch.long, device=device)

        if len(action_t.shape) == 0:
            action_t = action_t.unsqueeze(0)

        return patch_t, status_t, action_t, next_patch_t, next_status_t

    def compute_intrinsic_reward(
        self,
        obs: Dict[str, Any],
        action: Union[int, np.ndarray],
        next_obs: Dict[str, Any]
    ) -> float:
        """
        Computes intrinsic reward for a single state transition (used as env hook).
        Returns a Python float.
        """
        self.eval()
        with torch.no_grad():
            patch_t, status_t, action_t, next_patch_t, next_status_t = self._prep_inputs(obs, action, next_obs)
            
            phi_t = self.encoder(patch_t, status_t)
            phi_tp1 = self.encoder(next_patch_t, next_status_t)
            
            hat_phi_tp1 = self.forward_model(phi_t, action_t)
            
            # Intrinsic reward is scaled prediction error
            pred_error = 0.5 * torch.sum((phi_tp1 - hat_phi_tp1) ** 2, dim=-1)
            intrinsic_reward = self.eta * pred_error.item()
            
        return float(intrinsic_reward)

    def compute_loss(
        self,
        obs: Dict[str, torch.Tensor],
        action: torch.Tensor,
        next_obs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes forward dynamics loss, inverse dynamics loss, and total loss.
        """
        patch_t, status_t, action_t, next_patch_t, next_status_t = self._prep_inputs(obs, action, next_obs)
        
        phi_t = self.encoder(patch_t, status_t)
        phi_tp1 = self.encoder(next_patch_t, next_status_t)
        
        # 1. Inverse Dynamics Loss (predicting action)
        pred_action_logits = self.inverse_model(phi_t, phi_tp1)
        inverse_loss = nn.functional.cross_entropy(pred_action_logits, action_t)
        
        # 2. Forward Dynamics Loss (predicting next representation)
        hat_phi_tp1 = self.forward_model(phi_t, action_t)
        forward_loss = 0.5 * nn.functional.mse_loss(hat_phi_tp1, phi_tp1)
        
        # Combined Loss
        total_loss = (self.forward_loss_weight * forward_loss) + ((1.0 - self.forward_loss_weight) * inverse_loss)
        
        return total_loss, forward_loss, inverse_loss

    def update(
        self,
        obs: Dict[str, Any],
        action: Union[int, np.ndarray],
        next_obs: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Performs a single training step on the ICM networks.
        """
        self.train()
        self.optimizer.zero_grad()
        loss, forward_loss, inverse_loss = self.compute_loss(obs, action, next_obs)
        loss.backward()
        self.optimizer.step()
        
        return {
            "icm_loss": loss.item(),
            "icm_forward_loss": forward_loss.item(),
            "icm_inverse_loss": inverse_loss.item()
        }
