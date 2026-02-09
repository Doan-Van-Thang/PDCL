# pdcl/config.py
"""
Cấu hình hyperparameters theo bài báo Table 11
"""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class PDCLConfig:
    """
    Hyperparameters từ paper Table 11: The hyperparameters used for simulation experiments
    """
    
    # ============================================
    # TRAINING PARAMETERS (Table 11)
    # ============================================
    
    # Learning
    gamma: float = 0.99                      # Discount factor γ
    learning_rate: float = 1e-4              # Learning rate α_l
    batch_size: int = 256                    # Batch size N
    buffer_size: int = 20000                 # Buffer size N'
    
    # Prioritized Replay (α, β)
    priority_alpha: float = 0.6              # Priority exponent
    priority_beta: float = 0.4               # Importance sampling
    
    # Exploration
    epsilon_start: float = 1.0               # Initial exploration
    epsilon_end: float = 0.001               # Final exploration
    epsilon_decay: int = 10000               # Decay steps
    
    # Training
    total_steps: int = 300000                # Total learning steps N_ts
    target_update_freq: int = 1000           # Target network update frequency
    
    # Curriculum Learning
    eta: float = 0.7                         # Ratio RL/DA-CBS η
    
    # ============================================
    # NETWORK ARCHITECTURE (Section 5.5)
    # ============================================
    
    fov_size: int = 9                        # FOV size l×l (9×9)
    hidden_dim: int = 128                    # Hidden dimension
    num_actions: int = 5                     # Action space size
    
    # ============================================
    # ENVIRONMENT (Section 5.2)
    # ============================================
    
    history_len: int = 3                     # History frames
    num_agents_train: int = 3                # Agents during training (Algorithm 3)
    
    # ============================================
    # CURRICULUM LEARNING MAPS (Figure 8)
    # ============================================
    
    training_maps: List[str] = None          # Set in __post_init__
    
    def __post_init__(self):
        """Initialize training maps (easy → hard)"""
        self.training_maps = [
            'warehouse-14-14-2-2-2.yaml',    # ρ_o = 0.419 (easiest)
            'warehouse-14-14-2-2-1.yaml',    # ρ_o = 0.419
            'warehouse-14-14-3-2-1.yaml'     # ρ_o = 0.476 (hardest)
        ]
    
    # ============================================
    # PATHS
    # ============================================
    
    data_dir: str = 'data/pdcl'
    checkpoint_dir: str = 'checkpoints/pdcl'
    video_dir: str = 'videos/pdcl'
    log_dir: str = 'logs/pdcl'
    
    # ============================================
    # MONITORING
    # ============================================
    
    log_interval: int = 100                  # Log every N episodes
    save_interval: int = 1000                # Save checkpoint every N episodes
    video_interval: int = 10000               # Record video every N episodes


# Default config
DEFAULT_CONFIG = PDCLConfig()