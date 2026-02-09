# pdcl/network/pdcl_network.py
"""
Complete PDCL Policy Network 

Architecture (Figure 5):
1. Observation Encoder
2. TP-GDAT Communication
3. Dueling D3QN Head

1. ✅ Network nhận (B, N, ...) TRỰC TIẾP, không flatten
2. ✅ Communication LUÔN chạy trong training (không skip)
3. ✅ Priority/adjacency PHẢI được provide (không optional)
4. ✅ Tách rõ episode mode vs training mode
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple

from .encoder import ObservationEncoder
from .tp_gdat import TPGDATCommunication, create_communication_matrices_from_env
from .dueling_dqn import DuelingD3QNHead


class PDCLNetwork(nn.Module):
    """
    Complete PDCL policy network
    
    CRITICAL DESIGN:
    - Forward nhận (B, N, ...) trực tiếp
    - Communication LUÔN chạy (không skip)
    - Tách rõ episode mode vs training mode
    """
    
    def __init__(self,
                 fov_size: int = 9,
                 hidden_dim: int = 128,
                 num_actions: int = 5):
        super().__init__()
        
        self.fov_size = fov_size
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        
        # ============================================
        # COMPONENTS
        # ============================================
        
        self.encoder = ObservationEncoder(fov_size, hidden_dim)
        self.communication = TPGDATCommunication(hidden_dim)
        self.q_head = DuelingD3QNHead(hidden_dim, num_actions)
    
    def forward(self,
                observations: Dict[str, torch.Tensor],
                priority_matrix: torch.Tensor,
                adjacency_matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass - TRAINING MODE
        
        ✅ CRITICAL: Dùng cho TRAINING
        - Nhận priority_matrix + adjacency_matrix từ replay buffer
        - KHÔNG nhận env
        - LUÔN chạy communication
        
        Args:
            observations: Dict với observation tensors
                - channels: (B, N, 6, fov, fov)
                - heuristic_vector: (B, N, 4)
                - deadlock_vector: (B, N, 2)
                - time_vector: (B, N, 3)
            priority_matrix: (B, N, N) - từ replay buffer
            adjacency_matrix: (B, N, N) - từ replay buffer
        
        Returns:
            q_values: (B, N, num_actions)
        """
        # ============================================
        # VALIDATE INPUTS
        # ============================================
        
        batch_size = observations['channels'].size(0)
        num_agents = observations['channels'].size(1)
        
        assert priority_matrix.size() == (batch_size, num_agents, num_agents), \
            f"Priority matrix shape mismatch: {priority_matrix.size()} vs ({batch_size}, {num_agents}, {num_agents})"
        assert adjacency_matrix.size() == (batch_size, num_agents, num_agents), \
            f"Adjacency matrix shape mismatch: {adjacency_matrix.size()} vs ({batch_size}, {num_agents}, {num_agents})"
        
        # ============================================
        # ENCODE OBSERVATIONS (per-agent)
        # ============================================
        
        # Reshape to (B*N, C, fov, fov) for encoder
        channels_flat = observations['channels'].view(
            batch_size * num_agents, 6, self.fov_size, self.fov_size
        )
        heuristic_flat = observations['heuristic_vector'].view(batch_size * num_agents, 4)
        deadlock_flat = observations['deadlock_vector'].view(batch_size * num_agents, 2)
        time_flat = observations['time_vector'].view(batch_size * num_agents, 3)
        
        # Encode
        encoded_flat = self.encoder(
            channels_flat,
            heuristic_flat,
            deadlock_flat,
            time_flat
        )  # (B*N, hidden_dim)
        
        # Reshape back to (B, N, hidden_dim)
        encoded = encoded_flat.view(batch_size, num_agents, self.hidden_dim)
        
        # ============================================
        # TP-GDAT COMMUNICATION (LUÔN chạy!)
        # ============================================
        
        encoded = self.communication(
            encoded_features=encoded,
            adjacency_matrix=adjacency_matrix,
            priority_matrix=priority_matrix
        )  # (B, N, hidden_dim)
        
        # ============================================
        # Q-VALUES through Dueling D3QN
        # ============================================
        
        # Reshape to (B*N, hidden_dim) for Q-head
        encoded_flat = encoded.view(batch_size * num_agents, self.hidden_dim)
        
        q_values_flat = self.q_head(encoded_flat)  # (B*N, num_actions)
        
        # Reshape back to (B, N, num_actions)
        q_values = q_values_flat.view(batch_size, num_agents, self.num_actions)
        
        return q_values
    
    def forward_with_env(self,
                        observations: Dict[str, torch.Tensor],
                        env: 'DAMAPFEnvironment') -> torch.Tensor:
        """
        Forward pass - EPISODE COLLECTION MODE
        
        ✅ CRITICAL: Dùng cho EPISODE COLLECTION
        - Nhận env để compute priority_matrix + adjacency_matrix
        - KHÔNG dùng trong training
        
        Args:
            observations: Dict với observation tensors
                - channels: (N, 6, fov, fov) - single timestep
                - heuristic_vector: (N, 4)
                - deadlock_vector: (N, 2)
                - time_vector: (N, 3)
            env: DAMAPFEnvironment instance
        
        Returns:
            q_values: (N, num_actions)
        """
        # Get communication matrices từ env
        from ..network.tp_gdat import create_communication_matrices_from_env

        if observations['channels'].dim() == 5:
            raise ValueError("forward_with_env expects unbatched observations (N, C, H, W)")
        
        priority_matrix, adjacency_matrix = create_communication_matrices_from_env(
            env, top_n=2
        )
        
        # Add batch dimension
        priority_matrix = priority_matrix.unsqueeze(0).to(observations['channels'].device)
        adjacency_matrix = adjacency_matrix.unsqueeze(0).to(observations['channels'].device)
        
        # Add batch dimension to observations
        obs_batch = {
            'channels': observations['channels'].unsqueeze(0),
            'heuristic_vector': observations['heuristic_vector'].unsqueeze(0),
            'deadlock_vector': observations['deadlock_vector'].unsqueeze(0),
            'time_vector': observations['time_vector'].unsqueeze(0)
        }
        
        # Forward
        q_values = self.forward(obs_batch, priority_matrix, adjacency_matrix)
        
        # Remove batch dimension
        return q_values.squeeze(0)
    
    def select_action(self,
                     observations: Dict[str, torch.Tensor],
                     epsilon: float = 0.0,
                     env: Optional['DAMAPFEnvironment'] = None,
                     priority_matrix: Optional[torch.Tensor] = None,
                     adjacency_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Select action dùng epsilon-greedy policy
        
        ✅ CRITICAL: Hỗ trợ cả 2 modes:
        1. Episode collection: truyền env
        2. Evaluation: truyền priority_matrix + adjacency_matrix
        
        Args:
            observations: Observations dict
            epsilon: Exploration rate
            env: Environment (cho episode collection)
            priority_matrix: (N, N) or (B, N, N) - pre-computed
            adjacency_matrix: (N, N) or (B, N, N) - pre-computed
        
        Returns:
            actions: (N,) tensor of action indices
        """
        # Determine num_agents
        if observations['channels'].dim() == 4:
            # (N, C, fov, fov) - single timestep
            num_agents = observations['channels'].size(0)
            batch_mode = False
        else:
            # (B, N, C, fov, fov) - batch mode
            batch_size = observations['channels'].size(0)
            num_agents = observations['channels'].size(1)
            batch_mode = True
        
        # ============================================
        # EPSILON-GREEDY
        # ============================================
        
        if np.random.random() < epsilon:
            # Random actions
            if batch_mode:
                actions = torch.randint(0, self.num_actions, (batch_size, num_agents))
            else:
                actions = torch.randint(0, self.num_actions, (num_agents,))
        else:
            # Greedy actions
            with torch.no_grad():
                # Get Q-values
                if env is not None:
                    # Episode collection mode
                    assert not batch_mode, "env mode không support batch"
                    q_values = self.forward_with_env(observations, env)
                else:
                    # Evaluation/training mode
                    assert priority_matrix is not None and adjacency_matrix is not None, \
                        "Must provide priority_matrix + adjacency_matrix if env=None"
                    
                    # Ensure batch dimension
                    if not batch_mode:
                        obs_batch = {k: v.unsqueeze(0) for k, v in observations.items()}
                        p_batch = priority_matrix.unsqueeze(0) if priority_matrix.dim() == 2 else priority_matrix
                        a_batch = adjacency_matrix.unsqueeze(0) if adjacency_matrix.dim() == 2 else adjacency_matrix
                        
                        q_values = self.forward(obs_batch, p_batch, a_batch)
                        q_values = q_values.squeeze(0)
                    else:
                        q_values = self.forward(observations, priority_matrix, adjacency_matrix)
                
                actions = q_values.argmax(dim=-1)
        
        return actions


def create_pdcl_network(config) -> PDCLNetwork:
    """
    Factory function to create PDCL network
    
    Args:
        config: PDCLConfig instance
    
    Returns:
        PDCLNetwork instance
    """
    return PDCLNetwork(
        fov_size=config.fov_size,
        hidden_dim=config.hidden_dim,
        num_actions=config.num_actions
    )