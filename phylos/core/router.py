import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from phylos.modules.base import BrainMessage, BrainState

class NeuralRouter(nn.Module):
    """
    Thalamus-like routing center. Receives activation outputs from active modules,
    projects queries and keys, and routes information using Sinkhorn-Knopp Balanced Routing
    (Optimal Transport) to ensure uniform allocation and prevent winner-take-all collapse.
    """
    def __init__(self, routing_dim: int = 64, num_modules: int = 7, temperature: float = 0.2):
        super().__init__()
        self.routing_dim = routing_dim
        self.num_modules = num_modules
        self.temperature = temperature
        
        # Projections for Queries, Keys, and Values
        # Let's map each module to query and key spaces
        self.query_projs = nn.ModuleDict({
            m: nn.Linear(routing_dim, routing_dim, bias=False) for m in self._get_module_names()
        })
        self.key_projs = nn.ModuleDict({
            m: nn.Linear(routing_dim, routing_dim, bias=False) for m in self._get_module_names()
        })
        self.value_projs = nn.ModuleDict({
            m: nn.Linear(routing_dim, routing_dim, bias=False) for m in self._get_module_names()
        })

    def _get_module_names(self) -> List[str]:
        return [
            "sensory_cortex", "limbic", "hippocampus",
            "cerebellum", "prefrontal", "basal_ganglia", "social_valence"
        ]

    def sinkhorn_knopp(self, cost_matrix: torch.Tensor, epsilon: float = 0.1, max_iter: int = 20) -> torch.Tensor:
        """
        Solves the Optimal Transport problem using the Sinkhorn-Knopp algorithm
        to ensure balanced computational distribution across modules.
        
        Args:
            cost_matrix: [Batch x N_src x N_tgt] negative similarity costs
            epsilon: Entropy regularization coefficient
            max_iter: Maximum Sinkhorn iterations
        """
        batch_size, n_src, n_tgt = cost_matrix.shape
        
        # M = exp(-C / epsilon)
        # Bounded exponents to prevent NaN/Inf under extreme OOD inputs
        scaled_cost = torch.clamp(-cost_matrix / epsilon, min=-30.0, max=30.0)
        M = torch.exp(scaled_cost)
        
        # Scaling variables initialized to 1
        u = torch.ones((batch_size, n_src), device=cost_matrix.device) / n_src
        v = torch.ones((batch_size, n_tgt), device=cost_matrix.device) / n_tgt
        
        # Row and col targets
        r = torch.ones((batch_size, n_src), device=cost_matrix.device) / n_src
        c = torch.ones((batch_size, n_tgt), device=cost_matrix.device) / n_tgt
        
        for _ in range(max_iter):
            # u = r / (M v)
            M_v = torch.bmm(M, v.unsqueeze(-1)).squeeze(-1)
            u = r / (M_v + 1e-12)
            
            # v = c / (M^T u)
            MT_u = torch.bmm(M.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1)
            v = c / (MT_u + 1e-12)
            
        # P = diag(u) * M * diag(v)
        P = u.unsqueeze(-1) * M * v.unsqueeze(1)
        return P

    def forward(
        self, 
        module_outputs: Dict[str, torch.Tensor], 
        state: BrainState,
        routing_priors: Optional[torch.Tensor] = None
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Collects active module outputs, routes them using Sinkhorn-Knopp attention,
        and distributes routed inputs back to each module.
        
        Args:
            module_outputs: Dict of {module_name: activation_tensor} (shape: [Batch x Dim])
            state: The global BrainState.
            routing_priors: Optional [num_modules x num_modules] prior bias matrix from genome.
        Returns:
            Dict of {target_module: {source_module: routed_tensor}}
        """
        device = next(self.parameters()).device
        active_modules = [m for m in self._get_module_names() if m in module_outputs]
        n_act = len(active_modules)
        
        if n_act <= 1:
            # Nothing to route if 1 or 0 modules are active
            return {m: {} for m in active_modules}
            
        batch_size = next(iter(module_outputs.values())).shape[0]
        
        # 1. Project outputs to Queries, Keys, and Values
        queries = []
        keys = []
        values = []
        
        for m in active_modules:
            act = module_outputs[m].to(device)
            # Normalizing activation queries/keys to prevent logit explosion (OOD clamp)
            q = self.query_projs[m](act)
            q = q / (torch.norm(q, p=2, dim=-1, keepdim=True) + 1e-8)
            
            k = self.key_projs[m](act)
            k = k / (torch.norm(k, p=2, dim=-1, keepdim=True) + 1e-8)
            
            v = self.value_projs[m](act)
            
            queries.append(q)
            keys.append(k)
            values.append(v)
            
        # Stack queries: [Batch x N_act x Dim]
        Q = torch.stack(queries, dim=1)
        # Stack keys: [Batch x N_act x Dim]
        K = torch.stack(keys, dim=1)
        # Stack values: [Batch x N_act x Dim]
        V = torch.stack(values, dim=1)
        
        # 2. Compute similarity matrix: [Batch x N_act x N_act]
        # S_ij represents similarity from source i to target j
        sim = torch.bmm(Q, K.transpose(1, 2)) / self.temperature
        
        # Apply genetic priors if available
        if routing_priors is not None and n_act == self.num_modules:
            sim = sim + routing_priors.to(device).unsqueeze(0)
            
        # Cost matrix for optimal transport (higher similarity = lower cost)
        cost = -sim
        
        # 3. Solve for routing distribution via Sinkhorn-Knopp
        # P shape: [Batch x N_act x N_act] (source indices in dim 1, target indices in dim 2)
        P = self.sinkhorn_knopp(cost, epsilon=0.1, max_iter=15)
        
        # Scale routing matrix to act as attention weights (normalize columns/rows)
        # We multiply by n_act to maintain standard attention value scales
        routing_weights = P * n_act
        
        # 4. Route signals: compute routed values
        # Out shape: [Batch x N_act x Dim]
        # Each target gathers from all sources weighted by routing weights
        routed_outs = torch.bmm(routing_weights.transpose(1, 2), V)
        
        # 5. Pack outputs for individual modules
        routed_dict = {m: {} for m in active_modules}
        for j, tgt_m in enumerate(active_modules):
            for i, src_m in enumerate(active_modules):
                # Isolate routed contribution from src_m to tgt_m
                weight = routing_weights[:, i, j].unsqueeze(-1)  # [Batch x 1]
                val = V[:, i, :]  # [Batch x Dim]
                routed_dict[tgt_m][src_m] = weight * val
                
        return routed_dict
