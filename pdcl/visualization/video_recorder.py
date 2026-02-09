# pdcl/visualization/video_recorder.py
"""
Video Recorder cho PDCL Training

Record agent behavior tại checkpoints trong quá trình training
Dùng matplotlib để tạo animations
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, FFMpegWriter
from pathlib import Path
from typing import Dict, Optional

from ..core.environment import DAMAPFEnvironment


class VideoRecorder:
    """
    Record videos của agent behavior
    
    Features:
    - Record episode với current policy
    - Visualize agents, goals, obstacles
    - Show agent trails
    - Display metrics
    """
    
    def __init__(self,
                 output_dir: str = 'videos',
                 fps: int = 2,
                 dpi: int = 100):
        """
        Args:
            output_dir: Directory để save videos
            fps: Frames per second
            dpi: Resolution
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.dpi = dpi
        
        # Colors cho agents
        self.colors = plt.cm.rainbow(np.linspace(0, 1, 10))
    
    def record_episode(self,
                    network,
                    env: 'DAMAPFEnvironment',  
                    episode_num: int,
                    device: str = 'cpu',
                    max_steps: Optional[int] = None) -> str:
        """
        Record một episode với PRE-INITIALIZED environment.
        
        - env đã được tạo ở trainer
        - env đã có RRA* instances
        - trainer sẽ gọi env.reset() trước khi gọi hàm này
        
        Returns:
            Path to saved video file
        """
        network.eval()
        
        observations = env.reset()
        
        if max_steps is None:
            max_steps = env.max_steps
        
        # ============================================
        # COLLECT EPISODE DATA
        # ============================================
        
        episode_data = {
            'positions': [dict(env.agent_positions)],
            'actions': [],
            'rewards': [],
            'done': [dict(env.agent_done)]
        }
        
        steps = 0
        total_reward = 0
        
        while steps < max_steps:
            # Convert observations
            obs_tensors = self._observations_to_tensors(observations, env.num_agents, device)
            
            with torch.no_grad():
                actions_tensor = network.select_action(
                    obs_tensors,
                    epsilon=0.0,
                    env=env  
                )
            
            actions = {i: actions_tensor[i].item() for i in range(env.num_agents)}
            
            # Step
            next_observations, rewards, dones, infos = env.step(actions)
            
            # Record
            episode_data['positions'].append(dict(env.agent_positions))
            episode_data['actions'].append(actions)
            episode_data['rewards'].append(rewards)
            episode_data['done'].append(dict(env.agent_done))
            
            total_reward += sum(rewards.values())
            steps += 1
            observations = next_observations
            
            if dones['__all__']:
                break
        
        episode_data['total_steps'] = steps
        episode_data['total_reward'] = total_reward
        episode_data['training_step'] = episode_num
        episode_data['success_rate'] = sum(env.agent_done.values()) / env.num_agents
        
        # ============================================
        # CREATE VIDEO
        # ============================================
        
        video_path = self._create_video(episode_data, env, episode_num)
        
        network.train()
        
        return video_path

    
    def _create_video(self,
                     episode_data: Dict,
                     env: DAMAPFEnvironment,
                     episode_num: int) -> str:
        """Create video từ episode data"""
        filename = f'episode_{episode_num:06d}.mp4'
        output_path = self.output_dir / filename
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 10))
        
        def init():
            ax.clear()
            return []
        
        def update(frame):
            ax.clear()
            self._draw_frame(ax, env, episode_data, frame)
            return []
        
        # Create animation
        anim = FuncAnimation(
            fig, update, init_func=init,
            frames=len(episode_data['positions']),
            interval=1000//self.fps,
            blit=True
        )
        
        # Save video
        try:
            writer = FFMpegWriter(fps=self.fps, bitrate=1800)
            anim.save(str(output_path), writer=writer, dpi=self.dpi)
        except Exception as e:
            print(f"⚠️ FFMpeg không available, dùng pillow")
            anim.save(str(output_path), writer='pillow', fps=self.fps)
        
        plt.close(fig)
        
        return str(output_path)
    
    def _draw_frame(self, ax, env, episode_data, frame):
        """
        Draw single frame - ĐỒNG NHẤT với notebook visualization
        """
        positions = episode_data['positions'][frame]
        done_flags = episode_data['done'][frame]
        
        rows, cols = env.rows, env.cols
        obstacles = env.obstacles
        
        # ============================================
        # DRAW MAP (giống notebook)
        # ============================================
        
        for r in range(rows):
            for c in range(cols):
                if (r, c) in obstacles:
                    # Obstacle - màu xám đậm
                    rect = patches.Rectangle(
                        (c, r), 1, 1,
                        facecolor='#2C3E50',
                        edgecolor='white',
                        linewidth=0.5
                    )
                else:
                    # Free cell - trắng mờ
                    rect = patches.Rectangle(
                        (c, r), 1, 1,
                        facecolor='white',
                        edgecolor='gray',
                        linewidth=0.5,
                        alpha=0.5
                    )
                ax.add_patch(rect)
        
        # ============================================
        # COLORS (giống notebook)
        # ============================================
        
        colors = plt.cm.rainbow(np.linspace(0, 1, env.num_agents))
        
        # ============================================
        # DRAW GOALS 
        # ============================================
        
        for agent_info in env.agents_info:
            goal_idx = agent_info['goal']
            goal_r = goal_idx // env.cols
            goal_c = goal_idx % env.cols
            agent_id = agent_info['id']
            color = colors[agent_id]
            
            rect = patches.Rectangle(
                (goal_c + 0.2, goal_r + 0.2),
                0.6, 0.6,
                facecolor=color,
                alpha=0.5,
                zorder=2
            )
            ax.add_patch(rect)
            
            ax.text(goal_c + 0.5, goal_r + 0.5, f"G{agent_id}",
                ha='center', va='center',
                fontsize=8, fontweight='bold',
                zorder=2)
            
            ax.text(goal_c + 0.5, goal_r - 0.3,
                f"[{agent_info['et']},{agent_info['lt']}]",
                ha='center', va='top',
                fontsize=7,
                color=color)
        
        # ============================================
        # DRAW AGENT TRAILS (fade effect)
        # ============================================
        
        trail_length = 5
        for agent_id in range(env.num_agents):
            color = colors[agent_id]
            
            for t in range(max(0, frame - trail_length), frame):
                if t < len(episode_data['positions']):
                    trail_pos = episode_data['positions'][t][agent_id]
                    tr, tc = trail_pos
                    
                    # Fade alpha
                    alpha = 0.3 * (t - max(0, frame - trail_length) + 1) / trail_length
                    
                    trail_circle = patches.Circle(
                        (tc + 0.5, tr + 0.5),
                        0.15,
                        color=color,
                        alpha=alpha,
                        zorder=2
                    )
                    ax.add_patch(trail_circle)
        
        # ============================================
        # DRAW CURRENT AGENT POSITIONS (giống notebook)
        # ============================================
        
        for agent_id in range(env.num_agents):
            pos = positions[agent_id]
            r, c = pos
            color = colors[agent_id]
            
            # Done agents có alpha thấp
            alpha = 0.4 if done_flags[agent_id] else 1.0
            
            # Agent circle (giống notebook)
            circle = patches.Circle(
                (c + 0.5, r + 0.5),
                0.35,
                facecolor=color,
                alpha=alpha,
                zorder=3,
                edgecolor='black' if not done_flags[agent_id] else None,
                linewidth=2 if not done_flags[agent_id] else 0
            )
            ax.add_patch(circle)
            
            # Agent ID
            ax.text(c + 0.5, r + 0.5, str(agent_id),
                ha='center', va='center',
                color='white',
                fontweight='bold',
                fontsize=10,
                zorder=4)
        
        # ============================================
        # AXIS SETTINGS (giống notebook)
        # ============================================
        
        ax.set_xlim(0, cols)
        ax.set_ylim(0, rows)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        
        # Grid (giống notebook)
        ax.set_xticks([i + 0.5 for i in range(cols)])
        ax.set_yticks([i + 0.5 for i in range(rows)])
        ax.set_xticklabels(range(cols))
        ax.set_yticklabels(range(rows))
        ax.grid(True, alpha=0.3, color='black', linewidth=0.5)
        
        # Title (giống notebook style)
        success_count = sum(done_flags.values())
        title = f"Training Step {episode_data.get('training_step', 0):,} | Frame {frame}/{episode_data['total_steps']}\n"
        title += f"Success: {success_count}/{env.num_agents}"
        ax.set_title(title, fontsize=12, fontweight='bold')
    
    def _observations_to_tensors(self, observations, num_agents, device):
        """Convert observations to tensors"""
        channels = []
        heuristic = []
        deadlock = []
        time = []

        for agent_id in range(num_agents):
            obs = observations[agent_id]
            channels.append(obs['channels'])
            heuristic.append(obs['heuristic_vector'])
            deadlock.append(obs['deadlock_vector'])
            time.append(obs['time_vector'])
        
        return {
            'channels': torch.tensor(np.stack(channels), dtype=torch.float32).to(device),
            'heuristic_vector': torch.tensor(np.stack(heuristic), dtype=torch.float32).to(device),
            'deadlock_vector': torch.tensor(np.stack(deadlock), dtype=torch.float32).to(device),
            'time_vector': torch.tensor(np.stack(time), dtype=torch.float32).to(device)
        }