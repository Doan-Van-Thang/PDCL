# pdcl/network/encoder.py
"""
Observation Encoder - Figure 5 của paper

Encode agent observations thành feature vectors
Input:
- channels: (batch, 6, fov_size, fov_size)
- heuristic_vector: (batch, 4)
- deadlock_vector: (batch, 2)
- time_vector: (batch, 3)

Output:
- encoded_obs: (batch, hidden_dim)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ObservationEncoder(nn.Module):
    """
    Observation Encoder theo Figure 5
    
    Architecture:
    - 4x Conv2D + BatchNorm cho observation channels
    - 2x FC cho vector inputs
    - Combine và output hidden_dim features
    """
    
    def __init__(self, fov_size: int = 9, hidden_dim: int = 128):
        super().__init__()
        
        self.fov_size = fov_size
        self.hidden_dim = hidden_dim
        
        # ============================================
        # CONVOLUTIONAL LAYERS cho observation channels
        # Figure 5: Conv2d -> BatchNorm2d -> ReLU (x4)
        # ============================================
        
        self.conv1 = nn.Conv2d(6, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(32)
        
        self.conv4 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(32)
        
        # Calculate flattened size sau convolutions
        conv_output_size = fov_size * fov_size * 32
        
        # ============================================
        # FC LAYERS cho flattened conv output
        # Figure 5: Linear -> ReLU (x2)
        # ============================================
        
        self.fc_conv1 = nn.Linear(conv_output_size, 256)
        self.fc_conv2 = nn.Linear(256, hidden_dim)
        
        # ============================================
        # FC LAYERS cho auxiliary vectors
        # Figure 5: Linear -> ReLU (x2)
        # ============================================
        
        vector_input_size = 4 + 2 + 3  # heuristic + deadlock + time
        self.fc_vector1 = nn.Linear(vector_input_size, 64)
        self.fc_vector2 = nn.Linear(64, 64)
        
        # ============================================
        # COMBINE conv và vector features
        # Figure 5: Concatenate -> Linear -> ReLU (x2)
        # ============================================
        
        self.fc_combine1 = nn.Linear(hidden_dim + 64, hidden_dim)
        self.fc_combine2 = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self,
                channels: torch.Tensor,
                heuristic_vector: torch.Tensor,
                deadlock_vector: torch.Tensor,
                time_vector: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            channels: (batch, 6, fov_size, fov_size)
            heuristic_vector: (batch, 4)
            deadlock_vector: (batch, 2)
            time_vector: (batch, 3)
        
        Returns:
            encoded: (batch, hidden_dim)
        """
        # ============================================
        # Process observation channels
        # ============================================
        
        x = F.relu(self.bn1(self.conv1(channels)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers cho conv features
        x = F.relu(self.fc_conv1(x))
        conv_features = F.relu(self.fc_conv2(x))
        
        # ============================================
        # Process auxiliary vectors
        # ============================================
        
        vectors = torch.cat([heuristic_vector, deadlock_vector, time_vector], dim=1)
        v = F.relu(self.fc_vector1(vectors))
        vector_features = F.relu(self.fc_vector2(v))
        
        # ============================================
        # Combine features
        # ============================================
        
        combined = torch.cat([conv_features, vector_features], dim=1)
        x = F.relu(self.fc_combine1(combined))
        encoded = F.relu(self.fc_combine2(x))
        
        return encoded