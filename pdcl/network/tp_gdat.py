# pdcl/network/tp_gdat.py
"""
TP-GDAT: Two-head Priority-aware Graph Dynamic Attention Network 

Section 5.6: Multi-agent communication message aggregation mechanism

1. ✅ Priority dùng RRA* shortest path (KHÔNG dùng Manhattan)
2. ✅ Equation (15): Nhân priority TRƯỚC softmax
3. ✅ Dynamic attention đúng Definition 4
4. ✅ Query-dependent scoring
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict


class TPGDATCommunication(nn.Module):
    """
    TP-GDAT Communication theo Section 5.6
    
    Equations (14)-(17):
    - Equation (14): Two attention heads Θ1, Θ2
    - Equation (15): α_ij = (p_ij · exp(e_ij)) / Σ (p_ik · exp(e_ik)) 
    - Equation (16): Dynamic attention e(u_i, u_j)
    - Equation (17): Output concatenation
    """
    
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # ============================================
        # DYNAMIC ATTENTION parameters (Equation 16)
        # e(u_i, u_j) = a^T * LeakyReLU(W * [u_i || u_j])
        # ============================================
        
        self.W_query = nn.Linear(hidden_dim, hidden_dim)
        self.W_key = nn.Linear(hidden_dim, hidden_dim)
        self.W_attention = nn.Linear(hidden_dim * 2, hidden_dim)
        self.a_attention = nn.Linear(hidden_dim, 1)
        self.leaky_relu = nn.LeakyReLU(0.2)
        
        # ============================================
        # PROJECTION layer cho concatenated heads (Equation 17)
        # ============================================
        
        self.projection = nn.Linear(hidden_dim * 2, hidden_dim)
    
    def forward(self,
                encoded_features: torch.Tensor,
                adjacency_matrix: torch.Tensor,
                priority_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            encoded_features: (batch, num_agents, hidden_dim) - U^t
            adjacency_matrix: (batch, num_agents, num_agents) - S^t
            priority_matrix: (batch, num_agents, num_agents) - P^t
        
        Returns:
            aggregated_features: (batch, num_agents, hidden_dim)
        """
        batch_size, num_agents, hidden_dim = encoded_features.shape
        
        # ============================================
        # COMPUTE DYNAMIC ATTENTION SCORES (Equation 16)
        # ============================================
        
        attention_scores = self._compute_dynamic_attention(encoded_features)
        # Shape: (batch, num_agents, num_agents)
        
        # Apply adjacency mask
        attention_scores = attention_scores.masked_fill(
            adjacency_matrix == 0,
            -1e9
        )
        
        # ============================================
        # TWO ATTENTION HEADS (Equation 14 + 15)
        # ============================================
        
        # HEAD 1: WITH priority (Θ1)
        if priority_matrix is not None:
            priority_safe = priority_matrix.clamp(min=1e-8)
            log_priority = torch.log(priority_safe)
            
            priority_scores = attention_scores + log_priority
            priority_scores = priority_scores.masked_fill(
                adjacency_matrix == 0,
                -1e9
            )
            
            # Softmax normalization (Equation 15)
            head1_weights = F.softmax(priority_scores, dim=-1)
        else:
            # Nếu không có priority, head1 = head2
            head1_weights = F.softmax(attention_scores, dim=-1)
        
        # Handle NaN
        head1_weights = torch.where(
            torch.isnan(head1_weights),
            torch.zeros_like(head1_weights),
            head1_weights
        )
        
        # Aggregate
        head1_output = torch.bmm(head1_weights, encoded_features)
        
        # HEAD 2: WITHOUT priority (Θ2)
        head2_weights = F.softmax(attention_scores, dim=-1)
        head2_weights = torch.where(
            torch.isnan(head2_weights),
            torch.zeros_like(head2_weights),
            head2_weights
        )
        
        head2_output = torch.bmm(head2_weights, encoded_features)
        
        # ============================================
        # CONCATENATE AND PROJECT (Equation 17)
        # U^(t,') = ||_{p=1}^2 σ[Θ_p(U^t; S^t)]
        # ============================================
        
        concatenated = torch.cat([head1_output, head2_output], dim=-1)
        concatenated = F.relu(concatenated)
        output = self.projection(concatenated)
        
        return output
    
    def _compute_dynamic_attention(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute dynamic attention scores (Equation 16 + Definition 4)
        
        Query-dependent scoring
        
        Dynamic vs Static:
        - Static: same ranking for all queries
        - Dynamic: different queries can have different rankings
        
        Args:
            features: (batch, num_agents, hidden_dim)
        
        Returns:
            scores: (batch, num_agents, num_agents)
        """
        batch_size, num_agents, hidden_dim = features.shape
        
        query_features = self.W_query(features)  
        key_features = self.W_key(features)      
        
        # Expand for pairwise computation
        query_exp = query_features.unsqueeze(2).expand(
            batch_size, num_agents, num_agents, hidden_dim
        )
        key_exp = key_features.unsqueeze(1).expand(
            batch_size, num_agents, num_agents, hidden_dim
        )
        
        # Concatenate: [q_i || k_j]
        concat_features = torch.cat([query_exp, key_exp], dim=-1)
        
        # W * [q_i || k_j]
        transformed = self.W_attention(concat_features)
        
        # LeakyReLU
        activated = self.leaky_relu(transformed)
        
        # a^T * activated
        scores = self.a_attention(activated).squeeze(-1)
        
        return scores


def create_priority_matrix(
    agent_positions: np.ndarray,
    goal_positions: np.ndarray,
    agent_done: np.ndarray,
    rra_instances: Dict[int, 'RRAStar'], 
    fov_size: int = 9
) -> torch.Tensor:
    """
    Create priority matrix theo Section 5.6.1
    
    Priority equation (Equation 12)
    p^t_ij = c^t_j / l^t_j
    
    where:
    - c^t_j: congestion level (số agents trong 5x5 FOV)
    - l^t_j: SHORTEST PATH distance từ RRA* (KHÔNG phải Manhattan)
    
    Args:
        agent_positions: (num_agents, 2) positions
        goal_positions: (num_agents, 2) goals
        agent_done: (num_agents,) done flags
        rra_instances: Dict {agent_id: RRAStar instance}  
        fov_size: FOV size for communication
    
    Returns:
        priority: (num_agents, num_agents) priority matrix
    """
    num_agents = agent_positions.shape[0]
    priority = torch.zeros(num_agents, num_agents)
    
    FOV_DIRECT = 1      # 3x3
    FOV_CONGESTION = 2  # 5x5
    FOV_EXTENDED = 4    # 9x9
    
    for i in range(num_agents):
        for j in range(num_agents):
            if i == j:
                priority[i, j] = 0
                continue
            
            # Skip nếu agent j đã done
            if agent_done[j]:
                priority[i, j] = 0
                continue
            
            if agent_done[j]:
                continue
            
            pos_i = agent_positions[i]
            pos_j = agent_positions[j]
            
            # Check nếu j trong extended FOV của i
            dist_to_i = np.abs(pos_i - pos_j).max()  # Chebyshev distance
            
            if dist_to_i > FOV_EXTENDED:
                priority[i, j] = 0
                continue
            
            # 1. Distance to goal: Dùng RRA* SHORTEST PATH
            if j in rra_instances:
                rra = rra_instances[j]
                pos_j_tuple = tuple(pos_j.astype(int))
                dist_to_goal = rra.get_distance(pos_j_tuple)
                
                if dist_to_goal is None or dist_to_goal == 0:
                    dist_to_goal = 1  # Avoid division by zero
            else:
                # Fallback nếu không có RRA* (không nên xảy ra)
                dist_to_goal = int(np.abs(goal_positions[j] - pos_j).sum())
                if dist_to_goal == 0:
                    dist_to_goal = 1
            
            # 2. Congestion: count agents trong j's 5x5 FOV
            congestion = 0
            for k in range(num_agents):
                if k == j:
                    continue
                pos_k = agent_positions[k]
                if np.abs(pos_k - pos_j).max() <= FOV_CONGESTION:
                    congestion += 1
            
            # EQUATION (12): p_ij = c_j / l_j
            priority[i, j] = float(congestion) / float(dist_to_goal)
    
    return priority


def create_adjacency_matrix(
    agent_positions: np.ndarray,
    agent_done: np.ndarray,
    priority_matrix: torch.Tensor,
    top_n: int = 2,
    fov_size: int = 9
) -> torch.Tensor:
    """
    Create adjacency matrix cho communication
    
    Two-tier selection (Section 5.6.1):
    1. ALL agents trong 3x3 FOV (chưa done)
    2. Top-n highest priority agents trong 9x9 FOV
    
    Args:
        agent_positions: (num_agents, 2)
        agent_done: (num_agents,) done flags
        priority_matrix: (num_agents, num_agents)
        top_n: Number of top-priority agents (paper dùng n=2)
        fov_size: FOV size
    
    Returns:
        adjacency: (num_agents, num_agents) binary matrix
    """
    num_agents = agent_positions.shape[0]
    adjacency = torch.zeros(num_agents, num_agents)
    
    FOV_DIRECT = 1   # 3x3
    FOV_EXTENDED = 4 # 9x9
    
    for i in range(num_agents):
        # Agent có thể attend to itself
        adjacency[i, i] = 1
        
        # Step 1: Add ALL agents trong 3x3 FOV (not done)
        direct_neighbors = []
        extended_neighbors = []
        
        for j in range(num_agents):
            if i == j:
                continue
            
            # Skip agents đã done
            if agent_done[j]:
                continue
            
            pos_i = agent_positions[i]
            pos_j = agent_positions[j]
            dist = np.abs(pos_i - pos_j).max()
            
            if dist <= FOV_DIRECT:
                # Direct FOV: ALWAYS communicate
                adjacency[i, j] = 1
                direct_neighbors.append(j)
            elif dist <= FOV_EXTENDED:
                # Extended FOV: candidate cho top-n selection
                extended_neighbors.append(j)
        
        # Step 2: Select top-n từ extended FOV
        if extended_neighbors:
            # Get priorities
            neighbor_priorities = [
                (j, priority_matrix[i, j].item()) 
                for j in extended_neighbors
            ]
            
            # Sort by priority (descending)
            neighbor_priorities.sort(key=lambda x: x[1], reverse=True)
            
            # Select top-n
            for j, _ in neighbor_priorities[:top_n]:
                adjacency[i, j] = 1
    
    return adjacency


def create_communication_matrices_from_env(
    env: 'DAMAPFEnvironment',
    top_n: int = 2
) -> tuple:
    """
    Helper function để tạo priority và adjacency matrices từ environment
    
    Đảm bảo dùng RRA* instances từ environment
    
    Args:
        env: DAMAPFEnvironment instance
        top_n: Top-n priority agents
    
    Returns:
        (priority_matrix, adjacency_matrix)
    """
    # Get data from environment
    agent_positions = env.get_agent_positions()
    goal_positions = env.get_goal_positions()
    agent_done = env.get_agent_done()
    rra_instances = env.rra_instances
    
    # Create priority matrix (ĐÚNG với RRA*)
    priority_matrix = create_priority_matrix(
        agent_positions=agent_positions,
        goal_positions=goal_positions,
        agent_done=agent_done,
        rra_instances=rra_instances, 
        fov_size=env.fov_size
    )
    
    # Create adjacency matrix
    adjacency_matrix = create_adjacency_matrix(
        agent_positions=agent_positions,
        agent_done=agent_done,
        priority_matrix=priority_matrix,
        top_n=top_n,
        fov_size=env.fov_size
    )
    
    return priority_matrix, adjacency_matrix


# ============================================
# BACKWARD COMPATIBILITY: Old functions
# ============================================

def create_priority_matrix_legacy(
    agent_positions: np.ndarray,
    goal_positions: np.ndarray,
    agent_done: np.ndarray,
    obstacles: set,
    fov_size: int = 9
) -> torch.Tensor:
    print("⚠️ WARNING: Using legacy priority matrix WITHOUT RRA*")
    print("   This is NOT accurate according to the paper!")
    print("   Please use create_priority_matrix() with rra_instances")
    
    num_agents = agent_positions.shape[0]
    priority = torch.zeros(num_agents, num_agents)
    
    FOV_DIRECT = 1
    FOV_CONGESTION = 2
    FOV_EXTENDED = 4
    
    for i in range(num_agents):
        for j in range(num_agents):
            if i == j or agent_done[j]:
                continue
            
            pos_i = agent_positions[i]
            pos_j = agent_positions[j]
            goal_j = goal_positions[j]
            
            dist_to_i = np.abs(pos_i - pos_j).max()
            
            if dist_to_i > FOV_EXTENDED:
                continue
            
            dist_to_goal = int(np.abs(goal_j - pos_j).sum())
            if dist_to_goal == 0:
                dist_to_goal = 1
            
            congestion = 0
            for k in range(num_agents):
                if k == j:
                    continue
                pos_k = agent_positions[k]
                if np.abs(pos_k - pos_j).max() <= FOV_CONGESTION:
                    congestion += 1
            
            base_priority = float(congestion) / float(dist_to_goal)
            
            if dist_to_i <= FOV_DIRECT:
                priority[i, j] = base_priority * 2.0
            else:
                priority[i, j] = base_priority
    
    return priority