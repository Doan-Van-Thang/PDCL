# pdcl/network/dueling_dqn.py
"""
Dueling Double Deep Q-Network Head

Section 5.5: End-to-end DA-MAPF policy network
Equation (9): Q(s,a) = V(s) + (A(s,a) - mean(A(s,·)))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DuelingD3QNHead(nn.Module):
    """
    Dueling DQN output head
    
    Separates:
    - Value function V(s): Giá trị của state
    - Advantage function A(s,a): Lợi thế của từng action
    
    Combine theo Equation (9):
    Q(s,a) = V(s) + (A(s,a) - mean(A(s,·)))
    """
    
    def __init__(self, hidden_dim: int = 128, num_actions: int = 5):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        
        # ============================================
        # VALUE STREAM: V(s)
        # Linear -> ReLU -> Linear
        # ============================================
        
        self.value_fc1 = nn.Linear(hidden_dim, 128)
        self.value_fc2 = nn.Linear(128, 1)
        
        # ============================================
        # ADVANTAGE STREAM: A(s,a)
        # Linear -> ReLU -> Linear
        # ============================================
        
        self.advantage_fc1 = nn.Linear(hidden_dim, 128)
        self.advantage_fc2 = nn.Linear(128, num_actions)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            features: (batch, hidden_dim)
        
        Returns:
            q_values: (batch, num_actions)
        """
        # ============================================
        # VALUE STREAM
        # ============================================
        
        value = F.relu(self.value_fc1(features))
        value = self.value_fc2(value)  # (batch, 1)
        
        # ============================================
        # ADVANTAGE STREAM
        # ============================================
        
        advantage = F.relu(self.advantage_fc1(features))
        advantage = self.advantage_fc2(advantage)  # (batch, num_actions)
        
        # ============================================
        # COMBINE (Equation 9)
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,·)))
        # ============================================
        
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_values