# pdcl/evaluation/evaluator.py

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import json
from tqdm import tqdm

from ..network.pdcl_network import PDCLNetwork
from ..core.environment import DAMAPFEnvironment
from ..data.scenario_generator import load_scenario


class PDCLEvaluator:
    """
    Evaluator cho trained PDCL model
    
    Metrics (theo paper Section 6):
    - Success Rate: % agents đến goal TRONG time window
    - Average Customer Satisfaction (ACS)
    - Episode Length
    - Collision Rate
    """
    
    def __init__(self, 
                 checkpoint_path: str,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device cho inference
        """
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)
        
        # ============================================
        # LOAD CHECKPOINT
        # ============================================
        
        print(f"📂 Loading checkpoint: {checkpoint_path}")

        # Check if checkpoint exists and is a file
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"❌ Checkpoint not found: {checkpoint_path}")
        if checkpoint_path.is_dir():
            # Try to find .pth file in directory
            pth_files = list(checkpoint_path.glob('*.pth'))
            if not pth_files:
                raise FileNotFoundError(f"❌ No .pth files found in directory: {checkpoint_path}")
            checkpoint_path = pth_files[0]
            print(f"   Found checkpoint: {checkpoint_path.name}")

        checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
        
        # Extract config
        if 'config' in checkpoint:
            config = checkpoint['config']
            fov_size = config.fov_size
            hidden_dim = config.hidden_dim
            num_actions = config.num_actions
        else:
            # Default values
            fov_size = 9
            hidden_dim = 128
            num_actions = 5
        
        # ============================================
        # CREATE NETWORK
        # ============================================
        
        self.network = PDCLNetwork(
            fov_size=fov_size,
            hidden_dim=hidden_dim,
            num_actions=num_actions
        ).to(device)
        
        self.network.load_state_dict(checkpoint['policy_net'])
        self.network.eval()
        
        print(f"✅ Model loaded successfully")
        print(f"  Device: {device}")
        print(f"  Training episode: {checkpoint.get('episode', 'N/A')}")
        print(f"  Training steps: {checkpoint.get('total_steps', 'N/A')}")
    
    def evaluate_scenario(self, 
                         scenario_path: str,
                         render: bool = False,
                         render_interval: int = 5) -> Dict:
        """
        Evaluate model trên một scenario
                
        Args:
            scenario_path: Path to scenario YAML
            render: Có render không
            render_interval: Steps giữa các render
        
        Returns:
            Dict với evaluation metrics
        """
        # Load scenario
        scenario = load_scenario(scenario_path)
        env = DAMAPFEnvironment(scenario, fov_size=9)
        
        # Reset
        observations = env.reset()
        
        # Track metrics
        metrics = {
            'total_reward': 0,
            'steps': 0,
            'agents_succeeded': 0,
            'customer_satisfactions': [],
            'path_lengths': []
        }
        
        # Run episode
        while metrics['steps'] < env.max_steps:
            # Convert observations
            obs_tensors = self._observations_to_tensors(observations, env.num_agents, self.device)
            
            with torch.no_grad():
                actions_tensor = self.network.select_action(
                    observations=obs_tensors,
                    epsilon=0.0,
                    env=env  
                )
            
            actions = {i: actions_tensor[i].item() for i in range(env.num_agents)}
            
            # Step
            next_observations, rewards, dones, infos = env.step(actions)
            
            # Update metrics
            metrics['total_reward'] += sum(rewards.values())
            metrics['steps'] += 1
            
            # Render
            if render and metrics['steps'] % render_interval == 0:
                env.render()
            
            observations = next_observations
            
            if dones['__all__']:
                break
        
        agents_succeeded = 0
        for agent_id in range(env.num_agents):
            agent_info = env.agents_info[agent_id]
            if env.agent_done[agent_id] and env.agent_arrival_time[agent_id] is not None:
                arrival = env.agent_arrival_time[agent_id]
                if arrival <= agent_info['lt']:
                    agents_succeeded += 1
        
        metrics['agents_succeeded'] = agents_succeeded
        metrics['success_rate'] = agents_succeeded / env.num_agents
        
        # Customer Satisfaction cho mỗi agent
        for agent_id in range(env.num_agents):
            agent_info = env.agents_info[agent_id]
            
            if env.agent_done[agent_id] and env.agent_arrival_time[agent_id] is not None:
                arrival_time = env.agent_arrival_time[agent_id]
                cs = self._compute_cs(arrival_time, agent_info['et'], agent_info['lt'])
                metrics['customer_satisfactions'].append(cs)
            else:
                # Agent không đến goal
                metrics['customer_satisfactions'].append(0.0)
        
        # Average CS
        metrics['average_cs'] = np.mean(metrics['customer_satisfactions'])
        
        metrics['collision_rate'] = env.get_collision_rate()
        
        return metrics
    
    def evaluate_batch(self, 
                      scenario_dir: Path,
                      num_scenarios: int = 100,
                      show_progress: bool = True) -> Dict:
        """
        Evaluate trên batch of scenarios
        
        Args:
            scenario_dir: Directory chứa scenarios
            num_scenarios: Số scenarios để evaluate
            show_progress: Show progress bar
        
        Returns:
            Dict với aggregated metrics
        """
        scenario_files = sorted(list(scenario_dir.glob('*.yaml')))[:num_scenarios]
        
        if not scenario_files:
            raise ValueError(f"Không tìm thấy scenarios trong {scenario_dir}")
        
        print(f"🎯 Evaluating trên {len(scenario_files)} scenarios...")
        
        all_metrics = {
            'total_rewards': [],
            'success_rates': [],
            'average_cs': [],
            'episode_lengths': [],
            'collision_rates': []
        }
        
        # Evaluate từng scenario
        iterator = tqdm(scenario_files) if show_progress else scenario_files
        
        for scenario_file in iterator:
            try:
                metrics = self.evaluate_scenario(str(scenario_file), render=False)
                
                all_metrics['total_rewards'].append(metrics['total_reward'])
                all_metrics['success_rates'].append(metrics['success_rate'])
                all_metrics['average_cs'].append(metrics['average_cs'])
                all_metrics['episode_lengths'].append(metrics['steps'])
                all_metrics['collision_rates'].append(metrics['collision_rate'])
                
            except Exception as e:
                print(f"⚠️ Error evaluating {scenario_file.name}: {e}")
                continue
        
        # ============================================
        # COMPUTE SUMMARY STATISTICS
        # ============================================
        
        summary = {
            'num_scenarios': len(all_metrics['total_rewards']),
            'avg_total_reward': float(np.mean(all_metrics['total_rewards'])),
            'std_total_reward': float(np.std(all_metrics['total_rewards'])),
            'avg_success_rate': float(np.mean(all_metrics['success_rates'])),
            'std_success_rate': float(np.std(all_metrics['success_rates'])),
            'avg_customer_satisfaction': float(np.mean(all_metrics['average_cs'])),
            'std_customer_satisfaction': float(np.std(all_metrics['average_cs'])),
            'avg_episode_length': float(np.mean(all_metrics['episode_lengths'])),
            'std_episode_length': float(np.std(all_metrics['episode_lengths'])),
            'avg_collision_rate': float(np.mean(all_metrics['collision_rates'])),
            'raw_metrics': all_metrics
        }
        
        return summary
    
    def _compute_cs(self, arrival_time: int, et: int, lt: int) -> float:
        """Customer Satisfaction (Equation 1)"""
        if arrival_time <= et:
            return 1.0
        elif arrival_time < lt:
            return (lt - arrival_time) / (lt - et)
        else:
            return 0.0
    
    def _observations_to_tensors(self, observations: Dict, num_agents: int, device: str = 'cpu') -> Dict[str, torch.Tensor]:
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
            'channels': torch.tensor(np.stack(channels), dtype=torch.float32).to(self.device),
            'heuristic_vector': torch.tensor(np.stack(heuristic), dtype=torch.float32).to(self.device),
            'deadlock_vector': torch.tensor(np.stack(deadlock), dtype=torch.float32).to(self.device),
            'time_vector': torch.tensor(np.stack(time), dtype=torch.float32).to(self.device)
        }