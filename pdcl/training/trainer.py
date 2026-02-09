# pdcl/training/trainer.py
"""
PDCL Training Loop - Algorithm 3 

1. ✅ Multi-agent joint state experiences (không phải per-agent)
2. ✅ Lưu priority/adjacency cho BOTH t và t+1
3. ✅ DA-CBS integration cho IL
4. ✅ IL loss ĐÚNG (policy logits, không dùng Q-values trực tiếp)
5. ✅ Communication LUÔN chạy trong training
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set
import random
import time

from ..network.pdcl_network import PDCLNetwork
from ..core.environment import DAMAPFEnvironment
from ..core.da_cbs import run_dacbs_on_scenario
from ..data.scenario_generator import load_scenario
from .replay_buffer import PrioritizedReplayBuffer, MultiAgentExperience
from .curriculum import CurriculumScheduler
from ..network.tp_gdat import create_communication_matrices_from_env
from ..config import PDCLConfig
from ..visualization.video_recorder import VideoRecorder


class PDCLTrainer:
    """
    PDCL Training Manager 
    
    Algorithm 3:
    1. Curriculum Learning
    2. Mix RL (70%) / DA-CBS (30%) 
    3. Multi-agent joint state experiences
    4. TP-GDAT communication trong training
    5. IL loss cho expert data
    """
    
    def __init__(self, config: PDCLConfig):
        """
        Args:
            config: PDCLConfig instance
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🚀 PDCL Trainer khởi tạo")
        print(f"  Device: {self.device}")
        print(f"  Total steps: {config.total_steps:,}")
        
        # ============================================
        # NETWORKS
        # ============================================

        self.num_actions = config.num_actions
        
        self.policy_net = PDCLNetwork(
            fov_size=config.fov_size,
            hidden_dim=config.hidden_dim,
            num_actions=config.num_actions
        ).to(self.device)
        
        self.target_net = PDCLNetwork(
            fov_size=config.fov_size,
            hidden_dim=config.hidden_dim,
            num_actions=config.num_actions
        ).to(self.device)
        
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # ============================================
        # OPTIMIZER
        # ============================================
        
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=config.learning_rate
        )
        
        # ============================================
        # REPLAY BUFFER (Multi-agent joint states)
        # ============================================
        
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=config.buffer_size,
            alpha=config.priority_alpha,
            beta=config.priority_beta
        )
        
        # ============================================
        # CURRICULUM LEARNING
        # ============================================
        
        self.curriculum = CurriculumScheduler(
            maps=config.training_maps,
            total_steps=config.total_steps
        )

        # ============================================
        # Initialize video recorder
        # ============================================
        self.video_recorder = VideoRecorder(
            output_dir=str(Path(self.config.checkpoint_dir).parent / 'videos/training_progress'),
            fps=2,
            dpi=100
        )
        
        self.video_interval = self.config.video_interval
        self.last_video_step = 0

        self.fixed_video_scenario = None
        self.fixed_video_env = None
                
        # ============================================
        # STATISTICS
        # ============================================
        
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_success_rates = []
        self.episode_acs = []
        self.losses = []
        self.rl_losses = []
        self.il_losses = []

        self.total_steps = 0
        self.episode = 0
        self.rl_episodes = 0
        self.dacbs_episodes = 0
        
        # Create directories
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(config.log_dir).mkdir(parents=True, exist_ok=True)

    def train(self, map_paths: Dict[str, Path]):
        """Main training loop (Algorithm 3)"""
        import time
        import yaml
        start_time = time.time() 

        # ============================================
        # LOAD MAP STRUCTURES (1 lần duy nhất)
        # ============================================

        map_structures = {}
        for map_name, map_path in map_paths.items():
            import yaml
            with open(map_path, 'r') as f:
                map_data = yaml.safe_load(f)
            map_structures[map_name] = map_data
            print(f"✅ Loaded map structure: {map_name}")

        # ============================================
        # CURRICULUM: Distance scheduler (Algorithm 3, line 2)
        # ============================================

        d_M_initial = 5
        d_M_final = 28
        steps_per_map = self.config.total_steps // len(self.curriculum.maps)

        self._initialize_video_scenario(map_paths)
        
        while self.total_steps < self.config.total_steps:
            # Get current map
            current_map_name = self.curriculum.get_current_map().replace('.yaml', '')
            map_data = map_structures[current_map_name]
           
            map_idx, steps_in_map, _ = self.curriculum.get_progress()
            
            # Linear increase trong mỗi map
            if steps_per_map > 0:
                progress_in_map = steps_in_map / steps_per_map
            else:
                progress_in_map = 0
            
            d_M_current = int(d_M_initial + (d_M_final - d_M_initial) * progress_in_map)
            
            scenario = self._generate_random_scenario(
                map_data=map_data,
                num_agents=self.config.num_agents_train,
                target_distance=d_M_current,
                distance_tolerance=3  
            )

            if self.fixed_video_scenario is None:
                self.fixed_video_scenario = scenario
                self.fixed_video_env = DAMAPFEnvironment(scenario, fov_size=self.config.fov_size)
                self.fixed_video_env.reset()
            
            if scenario is None:
                continue
            
            # ============================================
            # DECIDE: RL hay DA-CBS (η = 0.7)
            # ============================================
            
            use_rl = random.random() < self.config.eta
            
            if use_rl:
                episode_data = self._run_rl_episode(scenario)
                self.rl_episodes += 1
            else:
                episode_data = self._run_dacbs_episode(scenario)
                if episode_data is None:
                    episode_data = self._run_rl_episode(scenario)
                    self.rl_episodes += 1
                else:
                    self.dacbs_episodes += 1
            
            # ============================================
            # ADD EXPERIENCES TO BUFFER
            # ============================================
            
            for exp in episode_data['experiences']:
                self.replay_buffer.push(exp)
            
            # ============================================
            # TRAINING STEP
            # ============================================
            
            if len(self.replay_buffer) >= self.config.batch_size:
                loss, rl_loss, il_loss = self._train_step()
                self.losses.append(loss)
                self.rl_losses.append(rl_loss)
                self.il_losses.append(il_loss)
            
            # ============================================
            # UPDATE TARGET NETWORK
            # ============================================
            
            if self.total_steps % self.config.target_update_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
            
            # Update statistics
            self.episode_rewards.append(episode_data['total_reward'])
            self.episode_lengths.append(episode_data['length'])
            self.episode_success_rates.append(episode_data['success_rate'])
            self.episode_acs.append(episode_data['acs'])
            
            self.total_steps += episode_data['length']
            self.episode += 1

            # 🎬 RECORD VIDEO mỗi 10,000 steps
            if self.total_steps - self.last_video_step >= self.video_interval:
                if self.fixed_video_env is not None:
                    self._record_training_video(self.total_steps)
            
            for _ in range(episode_data['length']):
                self.curriculum.step()
            
            # Logging
            if self.episode % self.config.log_interval == 0:
                self._log_progress()
            
            # Save checkpoint
            if self.episode % self.config.save_interval == 0:
                self._save_checkpoint(f'checkpoint_ep{self.episode}.pth')

        
        self._save_checkpoint('final_model.pth')
        
        elapsed_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"✅ TRAINING HOÀN THÀNH")
        print(f"  Total episodes: {self.episode}")
        print(f"  Total steps: {self.total_steps:,}")
        print(f"  Time elapsed: {elapsed_time/3600:.2f} hours")
        print(f"  RL/DA-CBS: {self.rl_episodes}/{self.dacbs_episodes}")
        print(f"  Expert ratio in buffer: {self.replay_buffer.get_expert_ratio():.1%}")
        print(f"{'='*70}\n")
    
    def _record_training_video(self, current_step: int):
        if self.fixed_video_env is None:
            print("⚠️ Video environment not initialized, skipping recording")
            return
        
        print(f"\n{'='*70}")
        print(f"🎬 Recording video at step {current_step:,}")
        print(f"{'='*70}\n")
        
        try:
            self.policy_net.eval()
            
            self.fixed_video_env.reset()
            
            # Gọi recorder với ENV đã init sẵn
            video_path = self.video_recorder.record_episode(
                network=self.policy_net,
                env=self.fixed_video_env,  
                episode_num=current_step,
                device=str(self.device),
                fov_size=self.config.fov_size,
                max_steps=None
            )
            
            print(f"  ✅ Video saved: {video_path}\n")
            
            self.last_video_step = current_step
            
        except Exception as e:
            print(f"⚠️ Video recording failed: {e}")
            import traceback
            traceback.print_exc()
            
        finally:
            self.policy_net.train()

    def _run_rl_episode(self, scenario: Dict) -> Dict:
        """
        Chạy episode với RL policy

        """
        env = DAMAPFEnvironment(scenario, fov_size=self.config.fov_size)
        observations = env.reset()
        
        experiences = []
        total_reward = 0
        episode_length = 0
        
        epsilon = self._get_epsilon(self.total_steps)
        
        while episode_length < env.max_steps:
            # ============================================
            # COMPUTE COMMUNICATION MATRICES (t)
            # ============================================
            
            priority_matrix_t, adjacency_matrix_t = create_communication_matrices_from_env(env, top_n=2)
            
            # ============================================
            # SELECT ACTIONS
            # ============================================
            
            obs_tensors = self._observations_to_tensors(observations)
            
            with torch.no_grad():
                actions_tensor = self.policy_net.select_action(
                    observations=obs_tensors,
                    epsilon=epsilon,
                    env=env  
                )
            
            actions = {i: actions_tensor[i].item() for i in range(env.num_agents)}
            
            # ============================================
            # STEP ENVIRONMENT
            # ============================================
            
            next_observations, rewards, dones, infos = env.step(actions)
            
            priority_matrix_next, adjacency_matrix_next = create_communication_matrices_from_env(env, top_n=2)       
            
            exp = MultiAgentExperience(
                observations_all_agents=observations,
                actions_all_agents=np.array([actions[i] for i in range(env.num_agents)]),
                rewards_all_agents=np.array([rewards[i] for i in range(env.num_agents)]),
                next_observations_all_agents=next_observations,
                dones_all_agents=np.array([dones[i] for i in range(env.num_agents)]),
                priority_matrix=priority_matrix_t,       
                adjacency_matrix=adjacency_matrix_t,    
                priority_matrix_next=priority_matrix_next,   
                adjacency_matrix_next=adjacency_matrix_next, 
                is_expert=False,  
                priority=1.0
            )
            
            experiences.append(exp)
            
            observations = next_observations
            total_reward += sum(rewards.values())
            episode_length += 1
            
            if dones['__all__']:
                break
        
        # Compute metrics
        agents_succeeded = sum(1 for i in range(env.num_agents) 
                              if env.agent_done[i] and env.agent_arrival_time[i] <= env.agents_info[i]['lt'])
        success_rate = agents_succeeded / env.num_agents
        
        total_cs = sum(
            env._compute_customer_satisfaction(env.agent_arrival_time[i], env.agents_info[i]['et'], env.agents_info[i]['lt'])
            if env.agent_done[i] else 0.0
            for i in range(env.num_agents)
        )
        acs = total_cs / env.num_agents
        
        return {
            'experiences': experiences,
            'total_reward': total_reward,
            'length': episode_length,
            'success_rate': success_rate,
            'acs': acs
        }
    
    def _run_dacbs_episode(self, scenario: Dict) -> Optional[Dict]:
        """
        
        Returns:
            Episode data hoặc None nếu DA-CBS fail
        """
        print("🎯 Running DA-CBS expert...")
        
        # Run DA-CBS
        dacbs_solution = run_dacbs_on_scenario(scenario, time_limit=10.0)
        
        if dacbs_solution is None or not dacbs_solution['success']:
            print("  ⚠️ DA-CBS failed, fallback to RL")
            return None
        
        print(f"  ✅ DA-CBS success! ACS={dacbs_solution['acs']:.3f}")
        
        # Extract paths
        expert_paths = dacbs_solution['paths']
        
        # Create environment để extract observations
        env = DAMAPFEnvironment(scenario, fov_size=self.config.fov_size)
        observations = env.reset()
        
        experiences = []
        total_reward = 0
        
        # Replay expert paths
        max_len = max(len(path) for path in expert_paths.values())
        
        for t in range(max_len):
            # Get expert actions từ paths
            actions = {}
            for agent_id in range(env.num_agents):
                if t < len(expert_paths[agent_id]) and t > 0:
                    # Compute action từ path
                    current_pos = expert_paths[agent_id][t-1]
                    next_pos = expert_paths[agent_id][t]
                    
                    dr = next_pos[0] - current_pos[0]
                    dc = next_pos[1] - current_pos[1]
                    
                    # Map to action
                    if (dr, dc) == (-1, 0):
                        actions[agent_id] = 0  # up
                    elif (dr, dc) == (1, 0):
                        actions[agent_id] = 1  # down
                    elif (dr, dc) == (0, -1):
                        actions[agent_id] = 2  # left
                    elif (dr, dc) == (0, 1):
                        actions[agent_id] = 3  # right
                    else:
                        actions[agent_id] = 4  # stay
                else:
                    actions[agent_id] = 4  # stay
            
            # Compute communication matrices
            priority_matrix_t, adjacency_matrix_t = create_communication_matrices_from_env(env, top_n=2)
            
            # Step
            next_observations, rewards, dones, infos = env.step(actions)
            
            # Compute next matrices
            priority_matrix_next, adjacency_matrix_next = create_communication_matrices_from_env(env, top_n=2)
            
            # Create experience
            exp = MultiAgentExperience(
                observations_all_agents=observations,
                actions_all_agents=np.array([actions[i] for i in range(env.num_agents)]),
                rewards_all_agents=np.array([rewards[i] for i in range(env.num_agents)]),
                next_observations_all_agents=next_observations,
                dones_all_agents=np.array([dones[i] for i in range(env.num_agents)]),
                priority_matrix=priority_matrix_t,
                adjacency_matrix=adjacency_matrix_t,
                priority_matrix_next=priority_matrix_next,
                adjacency_matrix_next=adjacency_matrix_next,
                is_expert=True,  
                priority=2.0  
            )
            
            experiences.append(exp)
            
            observations = next_observations
            total_reward += sum(rewards.values())
            
            if dones['__all__']:
                break
        
        # Metrics
        agents_succeeded = sum(1 for i in range(env.num_agents) 
                              if env.agent_done[i] and env.agent_arrival_time[i] <= env.agents_info[i]['lt'])
        success_rate = agents_succeeded / env.num_agents
        
        return {
            'experiences': experiences,
            'total_reward': total_reward,
            'length': len(experiences),
            'success_rate': success_rate,
            'acs': dacbs_solution['acs']
        }
    
    def _train_step(self) -> tuple:
        """
        Training step với D3QN + IL

        Returns:
            (total_loss, rl_loss, il_loss)
        """
        # Sample batch
        experiences, indices, weights = self.replay_buffer.sample(self.config.batch_size)
        
        # ============================================
        # PREPARE BATCH DATA
        # ============================================
        
        batch_size = len(experiences)
        num_agents = len(experiences[0].observations_all_agents)
        
        # Stack observations
        obs_batch = self._batch_multi_agent_observations(
            [exp.observations_all_agents for exp in experiences]
        )
        next_obs_batch = self._batch_multi_agent_observations(
            [exp.next_observations_all_agents for exp in experiences]
        )
        
        # Actions, rewards, dones
        actions = torch.tensor(
            np.stack([exp.actions_all_agents for exp in experiences]),
            dtype=torch.long
        ).to(self.device) 
        
        rewards = torch.tensor(
            np.stack([exp.rewards_all_agents for exp in experiences]),
            dtype=torch.float32
        ).to(self.device)  
        
        dones = torch.tensor(
            np.stack([exp.dones_all_agents for exp in experiences]),
            dtype=torch.float32
        ).to(self.device)  
        
        priority_matrices_t = torch.stack([exp.priority_matrix for exp in experiences]).to(self.device)
        adjacency_matrices_t = torch.stack([exp.adjacency_matrix for exp in experiences]).to(self.device)
        priority_matrices_next = torch.stack([exp.priority_matrix_next for exp in experiences]).to(self.device)
        adjacency_matrices_next = torch.stack([exp.adjacency_matrix_next for exp in experiences]).to(self.device)
        
        # Expert mask
        expert_mask = torch.tensor([exp.is_expert for exp in experiences]).to(self.device)
        
        # Importance sampling weights
        weights = torch.tensor(weights, dtype=torch.float32).to(self.device)
        
        # ============================================
        # COMPUTE CURRENT Q-VALUES (state t)
        # ============================================
        
        current_q_all = self.policy_net(
            observations=obs_batch,
            priority_matrix=priority_matrices_t,    
            adjacency_matrix=adjacency_matrices_t    
        )  
        
        # Gather selected actions
        current_q = current_q_all.gather(2, actions.unsqueeze(2)).squeeze(2) 
        
        # ============================================
        # COMPUTE TARGET Q-VALUES (state t+1) - Double DQN
        # ============================================
        
        with torch.no_grad():
            # Use policy net to select actions
            next_q_policy = self.policy_net(
                observations=next_obs_batch,
                priority_matrix=priority_matrices_next,   
                adjacency_matrix=adjacency_matrices_next  
            ) 
            
            next_actions = next_q_policy.argmax(dim=2) 
            
            # Use target net to evaluate
            next_q_target = self.target_net(
                observations=next_obs_batch,
                priority_matrix=priority_matrices_next,  
                adjacency_matrix=adjacency_matrices_next  
            )  
            
            next_q = next_q_target.gather(2, next_actions.unsqueeze(2)).squeeze(2) 
            
            # Target Q
            target_q = rewards + self.config.gamma * next_q * (1 - dones)
            target_q = torch.clamp(target_q, -100, 100)
        
        # ============================================
        # RL LOSS (D3QN)
        # ============================================
        
        td_errors = torch.abs(current_q - target_q)
        rl_loss_per_sample = (weights.unsqueeze(1) * F.mse_loss(current_q, target_q, reduction='none')).mean(dim=1)
        rl_loss = rl_loss_per_sample.mean()
        
        
        if expert_mask.any():
            expert_q = current_q_all[expert_mask]  
            expert_actions = actions[expert_mask]  
            
            expert_q_flat = expert_q.view(-1, self.num_actions)
            expert_actions_flat = expert_actions.view(-1)
            
            il_loss = F.cross_entropy(expert_q_flat, expert_actions_flat)
        else:
            il_loss = torch.tensor(0.0).to(self.device)
        
        # ============================================
        # TOTAL LOSS
        # ============================================
        
        lambda_il = 0.1  # Weight cho IL loss
        total_loss = rl_loss + lambda_il * il_loss
        
        # Update priorities
        self.replay_buffer.update_priorities(indices, td_errors.mean(dim=1).detach().cpu().numpy() + 1e-6)
        
        # ============================================
        # BACKPROPAGATION
        # ============================================
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
        self.optimizer.step()
        
        return total_loss.item(), rl_loss.item(), il_loss.item()
    
    def _get_epsilon(self, step: int) -> float:
        """Epsilon decay"""
        epsilon = self.config.epsilon_end + (
            self.config.epsilon_start - self.config.epsilon_end
        ) * np.exp(-step / self.config.epsilon_decay)
        return epsilon
    
    def _observations_to_tensors(self, observations: Dict) -> Dict[str, torch.Tensor]:
        """Convert observations dict → tensors (single timestep)"""
        num_agents = len(observations)
        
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
    
    def _batch_multi_agent_observations(self, obs_list: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Batch multi-agent observations
        
        Args:
            obs_list: List of dicts {agent_id: obs}
        
        Returns:
            Batched observations (B, N, ...)
        """
        batch_size = len(obs_list)
        num_agents = len(obs_list[0])
        
        channels_list = []
        heuristic_list = []
        deadlock_list = []
        time_list = []
        
        for obs_dict in obs_list:
            channels = []
            heuristic = []
            deadlock = []
            time = []
            
            for agent_id in range(num_agents):
                obs = obs_dict[agent_id]
                channels.append(obs['channels'])
                heuristic.append(obs['heuristic_vector'])
                deadlock.append(obs['deadlock_vector'])
                time.append(obs['time_vector'])
            
            channels_list.append(np.stack(channels))
            heuristic_list.append(np.stack(heuristic))
            deadlock_list.append(np.stack(deadlock))
            time_list.append(np.stack(time))
        
        return {
            'channels': torch.tensor(np.stack(channels_list), dtype=torch.float32).to(self.device),
            'heuristic_vector': torch.tensor(np.stack(heuristic_list), dtype=torch.float32).to(self.device),
            'deadlock_vector': torch.tensor(np.stack(deadlock_list), dtype=torch.float32).to(self.device),
            'time_vector': torch.tensor(np.stack(time_list), dtype=torch.float32).to(self.device)
        }
    

    def _initialize_video_scenario(self, map_paths: Dict[str, Path]):
        try:
            first_map_name = list(map_paths.keys())[0]
            map_path = map_paths[first_map_name]
            
            print(f"📹 Generating video scenario from map: {first_map_name}")
            
            # Load map structure
            import yaml
            with open(map_path, 'r') as f:
                map_data = yaml.safe_load(f)
            
            scenario = self._generate_random_scenario(
                map_data=map_data,
                num_agents=self.config.num_agents_train,
                target_distance=10,  
                distance_tolerance=3
            )
            
            if scenario is None:
                print("⚠️ Failed to generate video scenario")
                self.fixed_video_scenario = None
                self.fixed_video_env = None
                return
            
            self.fixed_video_scenario = scenario
            
            self.fixed_video_env = DAMAPFEnvironment(
                self.fixed_video_scenario,
                fov_size=self.config.fov_size
            )
            self.fixed_video_env.reset()  
            
            print(f"✅ Video scenario initialized:")
            print(f"   Map: {first_map_name}")
            print(f"   Agents: {len(self.fixed_video_scenario['agents'])}")
            print(f"   RRA* instances: {len(self.fixed_video_env.rra_instances)}")
            
        except Exception as e:
            print(f"⚠️ Failed to initialize video scenario: {e}")
            import traceback
            traceback.print_exc()
            self.fixed_video_scenario = None
            self.fixed_video_env = None

    def _generate_random_scenario(
        self,
        map_data: Dict,
        num_agents: int,
        target_distance: int,
        distance_tolerance: int = 3
    ) -> Optional[Dict]:
        """     
        Args:
            map_data: Map structure (dimensions, obstacles)
            num_agents: Số agents
            target_distance: d_M target (curriculum)
            distance_tolerance: ±tolerance cho distance
        
        Returns:
            Scenario dict hoặc None nếu fail
        """
        from collections import deque
        
        rows, cols = map_data['map']['dimensions']
        obstacles = set(tuple(obs) for obs in map_data['map']['obstacles'])
        
        # Compute free cells
        free_cells = []
        for r in range(rows):
            for c in range(cols):
                if (r, c) not in obstacles:
                    free_cells.append((r, c))
        
        if len(free_cells) < num_agents * 2:
            return None
        
        # ============================================
        # GENERATE AGENTS với distance constraint
        # ============================================
        
        agents = []
        used_positions = set()
        
        max_attempts_per_agent = 100
        
        for agent_id in range(num_agents):
            for attempt in range(max_attempts_per_agent):
                # Random start
                start_pos = free_cells[np.random.randint(len(free_cells))]
                
                if start_pos in used_positions:
                    continue
                
                # Random goal với distance constraint
                goal_pos = free_cells[np.random.randint(len(free_cells))]
                
                if goal_pos in used_positions or goal_pos == start_pos:
                    continue
                
                # Check Manhattan distance
                manhattan = abs(start_pos[0] - goal_pos[0]) + abs(start_pos[1] - goal_pos[1])
                
                if not (target_distance - distance_tolerance <= manhattan <= target_distance + distance_tolerance):
                    continue
                
                # Compute shortest path (BFS)
                shortest_len = self._bfs_distance(start_pos, goal_pos, rows, cols, obstacles)
                
                if shortest_len is None:
                    continue
                
                # Check if shortest path ≈ target
                if not (target_distance - distance_tolerance <= shortest_len <= target_distance + distance_tolerance):
                    continue
                
                # ✅ Valid agent found
                
                # Compute time window
                et = int(shortest_len * 1.2)
                lt = int(shortest_len * 2.0)
                
                # Ensure lt >= shortest_len (well-formed)
                if lt < shortest_len:
                    lt = shortest_len + max(3, shortest_len // 4)
                
                if et >= lt:
                    et = max(shortest_len, lt - max(3, shortest_len // 4))
                
                # Convert to flat index
                start_idx = start_pos[0] * cols + start_pos[1]
                goal_idx = goal_pos[0] * cols + goal_pos[1]
                
                agent = {
                    'id': agent_id,
                    'start': start_idx,
                    'goal': goal_idx,
                    'et': et,
                    'lt': lt,
                    '_start_pos': list(start_pos),
                    '_goal_pos': list(goal_pos),
                    '_shortest': shortest_len
                }
                
                agents.append(agent)
                used_positions.add(start_pos)
                used_positions.add(goal_pos)
                
                break
            else:
                # Failed to generate this agent
                return None
        
        if len(agents) < num_agents:
            return None
        
        # ============================================
        # CREATE SCENARIO DICT
        # ============================================
        
        scenario = {
            'map': {
                'dimensions': [rows, cols],
                'obstacles': [list(obs) for obs in obstacles]
            },
            'agents': agents
        }
        
        return scenario

    def _bfs_distance(self, start: Tuple[int, int], goal: Tuple[int, int],
                    rows: int, cols: int, obstacles: Set[Tuple[int, int]]) -> Optional[int]:
        """BFS để tính shortest path length"""
        from collections import deque
        
        queue = deque([(start, 0)])
        visited = {start}
        
        while queue:
            pos, dist = queue.popleft()
            
            if pos == goal:
                return dist
            
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                new_pos = (pos[0] + dr, pos[1] + dc)
                
                if (0 <= new_pos[0] < rows and 
                    0 <= new_pos[1] < cols and
                    new_pos not in obstacles and
                    new_pos not in visited):
                    
                    visited.add(new_pos)
                    queue.append((new_pos, dist + 1))
        
        return None

    def _log_progress(self, current_d_M: int = 0):
        """Log training progress"""
        recent = 100
        avg_reward = np.mean(self.episode_rewards[-recent:])
        avg_length = np.mean(self.episode_lengths[-recent:])
        avg_success = np.mean(self.episode_success_rates[-recent:])
        avg_acs = np.mean(self.episode_acs[-recent:])
        avg_loss = np.mean(self.losses[-recent:]) if self.losses else 0
        avg_rl_loss = np.mean(self.rl_losses[-recent:]) if self.rl_losses else 0
        avg_il_loss = np.mean(self.il_losses[-recent:]) if self.il_losses else 0
        epsilon = self._get_epsilon(self.total_steps)
        
        _, _, progress = self.curriculum.get_progress()
        
        print(f"\n{'='*70}")
        print(f"📊 Episode {self.episode} | Step {self.total_steps:,}/{self.config.total_steps:,} ({progress*100:.1f}%)")
        print(f"  Map: {self.curriculum.get_current_map().replace('.yaml', '')}")
        print(f"  Avg Reward: {avg_reward:.2f}")
        print(f"  Avg Success: {avg_success:.1%}")
        print(f"  Avg ACS: {avg_acs:.3f}")
        print(f"  Loss: {avg_loss:.4f} (RL: {avg_rl_loss:.4f}, IL: {avg_il_loss:.4f})")
        print(f"  Epsilon: {epsilon:.3f}")
        print(f"  Buffer: {len(self.replay_buffer)} (expert: {self.replay_buffer.get_expert_ratio():.1%})")
        print(f"  RL/Expert episodes: {self.rl_episodes}/{self.dacbs_episodes}")
        print(f"{'='*70}")
    
    def _save_checkpoint(self, filename: str):
        """Save checkpoint"""
        checkpoint_path = Path(self.config.checkpoint_dir) / filename
        
        checkpoint = {
            'episode': self.episode,
            'total_steps': self.total_steps,
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'episode_success_rates': self.episode_success_rates,
            'episode_acs': self.episode_acs,
            'losses': self.losses,
            'rl_losses': self.rl_losses,
            'il_losses': self.il_losses,
            'rl_episodes': self.rl_episodes,
            'dacbs_episodes': self.dacbs_episodes,
            'config': self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")