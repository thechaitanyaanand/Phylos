import os
import torch
import torch.nn as nn
from typing import Dict, Any, Optional

try:
    import psutil
except ImportError:
    psutil = None

class HardwareProfiler:
    """
    Profiles the performance and resource utilization of PHYLOS agents:
    - Estimating FLOPs per brain step dynamically based on active modules.
    - Tracking CPU RAM usage (footprint).
    - Logging CUDA VRAM allocation and peak usage if running on GPU.
    """
    def __init__(self, device: Optional[torch.device] = None):
        self.device = device if device is not None else torch.device("cpu")
        self.process = psutil.Process(os.getpid()) if psutil is not None else None

    def get_cpu_memory_mb(self) -> float:
        """Returns the resident set size (RSS) memory usage of the current process in MB."""
        if self.process is not None:
            return float(self.process.memory_info().rss / (1024 * 1024))
        return 0.0

    def get_cuda_metrics(self) -> Dict[str, float]:
        """Returns active and peak CUDA memory stats in MB if using a CUDA device."""
        if self.device.type == "cuda" and torch.cuda.is_available():
            return {
                "cuda_allocated_mb": float(torch.cuda.memory_allocated(self.device) / (1024 * 1024)),
                "cuda_max_allocated_mb": float(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)),
                "cuda_reserved_mb": float(torch.cuda.memory_reserved(self.device) / (1024 * 1024))
            }
        return {
            "cuda_allocated_mb": 0.0,
            "cuda_max_allocated_mb": 0.0,
            "cuda_reserved_mb": 0.0
        }

    def estimate_flops(self, brain: nn.Module, batch_size: int = 1) -> int:
        """
        Estimates total floating point operations (FLOPs) performed during a single brain forward step.
        Counts only the active modules and routing components for that step.
        """
        active_modules = []
        if hasattr(brain, "state") and hasattr(brain.state, "active_modules"):
            active_modules = brain.state.active_modules
            
        flops = 0
        
        # 1. Estimate FLOPs for each active brain module
        for name in active_modules:
            if hasattr(brain, "modules_dict") and name in brain.modules_dict:
                mod = brain.modules_dict[name]
                # Traverse linear layers and approximate FLOPs
                for m in mod.modules():
                    if isinstance(m, nn.Linear):
                        # Multiply-Accumulate counts as 2 FLOPs per weight
                        flops += 2 * m.in_features * m.out_features * batch_size
                        if m.bias is not None:
                            flops += m.out_features * batch_size
                            
        # 2. Estimate FLOPs for NeuralRouter projections and Sinkhorn routing
        n_act = len(active_modules)
        if n_act > 1 and hasattr(brain, "router"):
            router = brain.router
            routing_dim = getattr(router, "routing_dim", 64)
            
            # Key, Query, Value projections for each active module
            # (3 projections * n_act modules * Linear FLOPs)
            for name in active_modules:
                # Query projection (routing_dim -> routing_dim, bias=False)
                flops += 2 * routing_dim * routing_dim * batch_size
                # Key projection (routing_dim -> routing_dim, bias=False)
                flops += 2 * routing_dim * routing_dim * batch_size
                # Value projection (routing_dim -> routing_dim, bias=False)
                flops += 2 * routing_dim * routing_dim * batch_size
                
            # Similarity matrix computation: Q * K^T -> [Batch x N_act x N_act]
            # Q is [Batch x N_act x Dim], K^T is [Batch x Dim x N_act]
            # Dot products: 2 * N_act * N_act * Dim per batch item
            flops += 2 * n_act * n_act * routing_dim * batch_size
            
            # Sinkhorn-Knopp Routing iterations (usually 15 iterations)
            # Cost scaling and exponential: exponential cost is ~10 FLOPs per element
            flops += (10 + 2) * n_act * n_act * batch_size
            
            # Iterative scaling (15 iterations)
            # Each iteration does a batch matrix multiplication (bmm) and division:
            # - M_v = bmm(M, v) -> 2 * N_act * N_act * 1 FLOPs
            # - u = r / M_v -> N_act FLOPs
            # - MT_u = bmm(M.T, u) -> 2 * N_act * N_act * 1 FLOPs
            # - v = c / MT_u -> N_act FLOPs
            iter_flops = (2 * n_act * n_act + n_act + 2 * n_act * n_act + n_act)
            flops += 15 * iter_flops * batch_size
            
            # Construct final attention-weighted outputs: bmm(routing_weights^T, V)
            # weights^T is [Batch x N_act x N_act], V is [Batch x N_act x Dim]
            # Output is [Batch x N_act x Dim]
            flops += 2 * n_act * n_act * routing_dim * batch_size
            
        return flops

    def get_profile_summary(self, brain: nn.Module, batch_size: int = 1) -> Dict[str, Any]:
        """Runs profiling checks and returns a summary dict."""
        flops = self.estimate_flops(brain, batch_size)
        cpu_mem = self.get_cpu_memory_mb()
        cuda_metrics = self.get_cuda_metrics()
        
        # Calculate active parameter count
        active_modules = []
        if hasattr(brain, "state") and hasattr(brain.state, "active_modules"):
            active_modules = brain.state.active_modules
            
        active_params = 0
        total_params = 0
        
        # Count params in modules
        if hasattr(brain, "modules_dict"):
            for name, m in brain.modules_dict.items():
                m_params = sum(p.numel() for p in m.parameters())
                total_params += m_params
                if name in active_modules:
                    active_params += m_params
                    
        # Count params in router
        if hasattr(brain, "router"):
            r_params = sum(p.numel() for p in brain.router.parameters())
            total_params += r_params
            # Query/key/value projections are active for active modules only
            if len(active_modules) > 1:
                router = brain.router
                routing_dim = getattr(router, "routing_dim", 64)
                # Count only the projections that are queried
                # Each is a weight matrix of size [routing_dim x routing_dim]
                # Three projections per active module
                active_params += 3 * (routing_dim * routing_dim) * len(active_modules)
            else:
                # If only 1 module active, router is bypassed, parameters inactive
                pass
                
        # Count other top-level params (like routing priors)
        exclude_ids = set()
        if hasattr(brain, "modules_dict"):
            for m in brain.modules_dict.values():
                for p in m.parameters():
                    exclude_ids.add(id(p))
        if hasattr(brain, "router"):
            for p in brain.router.parameters():
                exclude_ids.add(id(p))
        top_params = sum(p.numel() for p in brain.parameters() if id(p) not in exclude_ids)
        total_params += top_params
        active_params += top_params
        
        return {
            "estimated_flops": flops,
            "cpu_memory_mb": cpu_mem,
            "active_parameters": active_params,
            "total_parameters": total_params,
            **cuda_metrics
        }
