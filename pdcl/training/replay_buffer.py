# pdcl/training/replay_buffer.py
"""
Prioritized Experience Replay Buffer 

Theo paper Table 11:
- Buffer size N' = 20,000
- Priority α = 0.6
- Importance sampling β = 0.4
"""

import numpy as np
from collections import deque, namedtuple
from typing import List, Tuple, Dict

MultiAgentExperience = namedtuple('MultiAgentExperience', [
    'observations_all_agents',        # Dict {agent_id: obs}
    'actions_all_agents',             # (num_agents,)
    'rewards_all_agents',             # (num_agents,)
    'next_observations_all_agents',   # Dict {agent_id: next_obs}
    'dones_all_agents',               # (num_agents,)

    # current graph
    'priority_matrix',                # (num_agents, num_agents)
    'adjacency_matrix',               # (num_agents, num_agents)

    # next graph 
    'priority_matrix_next',           # (num_agents, num_agents)
    'adjacency_matrix_next',          # (num_agents, num_agents)

    'is_expert',                      # bool
    'priority'                        # float
])

class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay
    
    Lưu multi-agent joint states thay vì per-agent experiences
    
    Paper Table 11:
    - α = 0.6: Priority exponent
    - β = 0.4: Importance sampling exponent
    """
    
    def __init__(self, 
                 capacity: int = 20000,
                 alpha: float = 0.6,
                 beta: float = 0.4):
        """
        Args:
            capacity: Buffer size (Table 11: N' = 20,000)
            alpha: Priority exponent (Table 11: α = 0.6)
            beta: Importance sampling (Table 11: β = 0.4)
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
    
    def push(self, experience: MultiAgentExperience):
        """
        Thêm multi-agent joint state experience vào buffer
                
        Initial priority = max của priorities hiện tại
        """
        if hasattr(experience, 'priority') and experience.priority is not None:
            initial_priority = experience.priority
        else:
            initial_priority = max(self.priorities) if self.priorities else 1.0
        
        self.buffer.append(experience)
        self.priorities.append(initial_priority)
    
    def sample(self, batch_size: int) -> Tuple[List[MultiAgentExperience], np.ndarray, np.ndarray]:
        """
        Sample batch với prioritized sampling
                
        Returns:
            experiences: List of MultiAgentExperience
            indices: Indices của sampled experiences
            weights: Importance sampling weights
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        # Convert priorities to probabilities
        priorities = np.array(self.priorities)
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(
            len(self.buffer), 
            batch_size, 
            p=probs, 
            replace=False
        )
        
        # Get experiences
        experiences = [self.buffer[idx] for idx in indices]
        
        # Compute importance sampling weights
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize
        
        return experiences, indices, weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        Update priorities sau training step
        
        Priority = |TD error| + ε
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = max(priority, 1e-6)
    
    def __len__(self):
        return len(self.buffer)
    
    def get_expert_ratio(self) -> float:
        """
        Tính ratio của expert data trong buffer
        
        Returns:
            Ratio (0-1) của expert experiences
        """
        if len(self.buffer) == 0:
            return 0.0
        
        expert_count = sum(1 for exp in self.buffer if exp.is_expert)
        return expert_count / len(self.buffer)