# pdcl/visualization/plotter.py
"""
Training Curve Plotter

Visualize training progress:
- Episode rewards
- Episode lengths
- Success rates
- ACS (Average Customer Satisfaction)
- Losses
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional


class TrainingPlotter:
    """
    Plot training curves
    
    Generate figures cho:
    - Training progress
    - Performance metrics
    - Comparison với baselines
    """
    
    def __init__(self, output_dir: str = 'logs/plots'):
        """
        Args:
            output_dir: Directory để save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_training_curves(self,
                            episode_rewards: List[float],
                            episode_lengths: List[float],
                            episode_success_rates: List[float],
                            episode_acs: List[float],
                            losses: List[float],
                            window: int = 100) -> str:
        """
        Plot training curves
        
        Args:
            episode_rewards: List episode rewards
            episode_lengths: List episode lengths
            episode_success_rates: List success rates
            episode_acs: List ACS values
            losses: List losses
            window: Moving average window
        
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # ============================================
        # EPISODE REWARDS
        # ============================================
        
        ax = axes[0, 0]
        ax.plot(episode_rewards, alpha=0.3, label='Raw', linewidth=0.5)
        
        if len(episode_rewards) > window:
            moving_avg = self._moving_average(episode_rewards, window)
            ax.plot(moving_avg, label=f'MA-{window}', linewidth=2, color='red')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Reward')
        ax.set_title('Episode Rewards')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # ============================================
        # EPISODE LENGTHS
        # ============================================
        
        ax = axes[0, 1]
        ax.plot(episode_lengths, alpha=0.3, label='Raw', linewidth=0.5)
        
        if len(episode_lengths) > window:
            moving_avg = self._moving_average(episode_lengths, window)
            ax.plot(moving_avg, label=f'MA-{window}', linewidth=2, color='red')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Length (steps)')
        ax.set_title('Episode Lengths')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # ============================================
        # SUCCESS RATES
        # ============================================
        
        ax = axes[0, 2]
        ax.plot(episode_success_rates, alpha=0.3, label='Raw', linewidth=0.5)
        
        if len(episode_success_rates) > window:
            moving_avg = self._moving_average(episode_success_rates, window)
            ax.plot(moving_avg, label=f'MA-{window}', linewidth=2, color='red')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Success Rate')
        ax.set_title('Success Rates')
        ax.set_ylim([0, 1.1])
        ax.legend()
        ax.grid(alpha=0.3)
        
        # ============================================
        # AVERAGE CUSTOMER SATISFACTION (ACS)
        # ============================================
        
        ax = axes[1, 0]
        ax.plot(episode_acs, alpha=0.3, label='Raw', linewidth=0.5)
        
        if len(episode_acs) > window:
            moving_avg = self._moving_average(episode_acs, window)
            ax.plot(moving_avg, label=f'MA-{window}', linewidth=2, color='red')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('ACS')
        ax.set_title('Average Customer Satisfaction')
        ax.set_ylim([0, 1.1])
        ax.legend()
        ax.grid(alpha=0.3)
        
        # ============================================
        # TRAINING LOSS
        # ============================================
        
        ax = axes[1, 1]
        if losses:
            ax.plot(losses, alpha=0.3, label='Raw', linewidth=0.5)
            
            if len(losses) > window:
                moving_avg = self._moving_average(losses, window)
                ax.plot(moving_avg, label=f'MA-{window}', linewidth=2, color='red')
        
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.set_yscale('log')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # ============================================
        # REWARD DISTRIBUTION
        # ============================================
        
        ax = axes[1, 2]
        ax.hist(episode_rewards, bins=50, alpha=0.7, edgecolor='black')
        mean_reward = np.mean(episode_rewards)
        ax.axvline(mean_reward, color='r', linestyle='--', 
                  label=f'Mean: {mean_reward:.2f}', linewidth=2)
        ax.set_xlabel('Total Reward')
        ax.set_ylabel('Frequency')
        ax.set_title('Reward Distribution')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        output_path = self.output_dir / 'training_curves.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"💾 Training curves saved: {output_path}")
        
        return str(output_path)
    
    def _moving_average(self, data: List[float], window: int) -> np.ndarray:
        """Compute moving average"""
        return np.convolve(data, np.ones(window)/window, mode='valid')