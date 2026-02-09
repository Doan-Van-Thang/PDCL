# pdcl/core/environment.py
"""
DA-MAPF Environment cho PDCL Training

Paper references:
- Section 5.2: Observation space
- Section 5.4: Reward function (Table 4)
- Equation (1): Customer satisfaction
"""

import numpy as np
from typing import Dict, Tuple, List, Set, Optional
from collections import deque

from .rra_star import RRAStar


class DAMAPFEnvironment:
    """
    Multi-agent pathfinding environment với time windows

    - Oscillation tracking mỗi step (không qua reward)
    - Collision = reward penalty, KHÔNG resolve hard
    - Track arrival_time riêng cho mỗi agent
    - Reward function encode time window
    """
    
    # Action space (Section 5.3)
    ACTIONS = {
        0: (-1, 0),  # up
        1: (1, 0),   # down
        2: (0, -1),  # left
        3: (0, 1),   # right
        4: (0, 0)    # stay
    }
    
    # Reward values từ Table 4
    REWARDS = {
        'move_closer': -0.05,      # Row 1
        'move_away': -0.10,        # Row 2
        'collision': -2.0,         # Row 3
        'stay_base': -0.175,       # Row 4 base
        'oscillation': -0.30,      # Row 5
        'goal_base': 1.0,          # Row 6 base
        'goal_cs_multiplier': 4.0  # Row 6 CS multiplier
    }
    
    def __init__(self, 
                 scenario: Dict,
                 fov_size: int = 9,
                 history_len: int = 3,
                 max_steps: Optional[int] = None):
        """
        Args:
            scenario: Dict với 'map' và 'agents'
            fov_size: FOV size (paper dùng 9x9)
            history_len: Số history frames (paper dùng 3)
            max_steps: Max steps per episode
        """
        # Map configuration
        self.dimensions = tuple(scenario['map']['dimensions'])
        self.rows, self.cols = self.dimensions
        self.obstacles = set(tuple(obs) for obs in scenario['map']['obstacles'])
        
        # Agent configuration
        self.num_agents = len(scenario['agents'])
        self.agents_info = self._parse_agents(scenario['agents'])
        
        # FOV và history
        self.fov_size = fov_size
        self.fov_radius = fov_size // 2
        self.history_len = history_len
        
        # Episode configuration
        if max_steps is None:
            max_lt = max(agent['lt'] for agent in self.agents_info)
            self.max_steps = int(max_lt * 1.2)
        else:
            self.max_steps = max_steps
        
        # State variables (initialized trong reset())
        self.current_step = 0
        self.agent_positions: Dict[int, Tuple[int, int]] = {}
        self.agent_done: Dict[int, bool] = {}
        self.agent_arrival_time: Dict[int, int] = {}  
        self.position_history: Dict[int, deque] = {}
        
        # RRA* instances cho mỗi agent
        self.rra_instances: Dict[int, RRAStar] = {}
        
        self.oscillation_positions: Dict[int, deque] = {}
        
        # Stagnation tracking
        self.stagnation_count: Dict[int, int] = {}
        
        # Collision tracking để compute metrics đúng
        self.collision_count = 0
        self.total_actions = 0
    
    def _parse_agents(self, agents_list: List[Dict]) -> List[Dict]:
        """Parse agents từ scenario format"""
        parsed = []
        for agent in agents_list:
            parsed.append({
                'id': agent['id'],
                'start': agent['start'],
                'goal': agent['goal'],
                'et': agent['et'],
                'lt': agent['lt']
            })
        return parsed
    
    def reset(self) -> Dict[int, Dict]:
        """
        Reset environment cho episode mới
        
        Returns:
            Dict observations cho mỗi agent
        """
        self.current_step = 0
        
        # Initialize agent positions
        self.agent_positions = {}
        self.agent_done = {}
        self.agent_arrival_time = {}  
        
        for agent_info in self.agents_info:
            agent_id = agent_info['id']
            start_idx = agent_info['start']
            
            start_pos = self._idx_to_pos(start_idx)
            self.agent_positions[agent_id] = start_pos
            self.agent_done[agent_id] = False
            self.agent_arrival_time[agent_id] = -1  # -1 = chưa arrive
        
        # Initialize history
        self.position_history = {
            agent_id: deque([self.agent_positions[agent_id]], maxlen=self.history_len)
            for agent_id in range(self.num_agents)
        }
        
        #Initialize oscillation tracking
        self.oscillation_positions = {
            i: deque(maxlen=4) for i in range(self.num_agents)
        }
        
        # Initialize stagnation
        self.stagnation_count = {i: 0 for i  in range(self.num_agents)}
        
        # Reset collision tracking
        self.collision_count = 0
        self.total_actions = 0
        
        # Pre-compute RRA* cho mỗi agent
        self._compute_rra_instances()
        
        # Get initial observations
        observations = self._get_observations()
        
        return observations
    
    def step(self, actions: Dict[int, int]) -> Tuple[Dict, Dict, Dict, Dict]:
        """
        Execute actions cho tất cả agents
        
        1. Update oscillation_positions TRƯỚC reward
        2. Collision = penalty, KHÔNG resolve hard
        3. Track arrival_time khi agent reaches goal
        
        Args:
            actions: Dict {agent_id: action_id}
        
        Returns:
            observations, rewards, dones, infos
        """
        self.current_step += 1
        self.total_actions += self.num_agents
        
        # COMPUTE NEW POSITIONS
        
        new_positions = {}
        for agent_id, action in actions.items():
            if self.agent_done[agent_id]:
                # Agent đã đến goal, stay ở đó
                new_positions[agent_id] = self.agent_positions[agent_id]
            else:
                dr, dc = self.ACTIONS[action]
                r, c = self.agent_positions[agent_id]
                new_pos = (r + dr, c + dc)
                
                # Check validity (obstacles + map bounds)
                if self._is_valid_position(new_pos):
                    new_positions[agent_id] = new_pos
                else:
                    # Invalid move, stay in place
                    new_positions[agent_id] = self.agent_positions[agent_id]

        vertex_conflicts, edge_conflicts = self._detect_conflicts(
            self.agent_positions, 
            new_positions
        )
        
        # Count collisions for metrics
        self.collision_count += len(vertex_conflicts) + len(edge_conflicts)
        
        # ============================================
        # COMPUTE REWARDS (với conflict penalties)
        # ============================================
        
        rewards = {}
        for agent_id in range(self.num_agents):
            if self.agent_done[agent_id]:
                rewards[agent_id] = 0.0
            else:
                # Check if agent involved in conflict
                has_vertex_conflict = agent_id in vertex_conflicts
                has_edge_conflict = agent_id in edge_conflicts
                
                rewards[agent_id] = self._compute_reward(
                    agent_id,
                    self.agent_positions[agent_id],
                    new_positions[agent_id],
                    has_vertex_conflict or has_edge_conflict
                )
        
        
        for agent_id in range(self.num_agents):
            old_pos = self.agent_positions[agent_id]
            self.agent_positions[agent_id] = new_positions[agent_id]
            
            self.oscillation_positions[agent_id].append(new_positions[agent_id])
            
            self.position_history[agent_id].append(new_positions[agent_id])
            
            if not self.agent_done[agent_id]:
                goal_idx = self.agents_info[agent_id]['goal']
                goal_pos = self._idx_to_pos(goal_idx)
                
                if new_positions[agent_id] == goal_pos:
                    self.agent_done[agent_id] = True
                    self.agent_arrival_time[agent_id] = self.current_step  
        
        # ============================================
        # GET OBSERVATIONS
        # ============================================
        
        observations = self._get_observations()
        
        # ============================================
        # CHECK EPISODE DONE
        # ============================================
        
        agent_dones = {
            agent_id: self.agent_done[agent_id] or self.current_step >= self.max_steps
            for agent_id in range(self.num_agents)
        }
        
        dones = {
            **agent_dones,
            '__all__': all(agent_dones.values()) or self.current_step >= self.max_steps
        }
        
        # ============================================
        # ADDITIONAL INFO
        # ============================================
        
        infos = {
            agent_id: {
                'position': self.agent_positions[agent_id],
                'time_elapsed': self.current_step,
                'at_goal': self.agent_done[agent_id],
                'arrival_time': self.agent_arrival_time[agent_id]  
            }
            for agent_id in range(self.num_agents)
        }
        
        return observations, rewards, dones, infos
    
    def _detect_conflicts(self, 
                         old_positions: Dict[int, Tuple[int, int]],
                         new_positions: Dict[int, Tuple[int, int]]) -> Tuple[Set[int], Set[int]]:
        vertex_conflicts = set()
        edge_conflicts = set()

        for agent_id, pos in new_positions.items():
            if pos in self.obstacles:
                vertex_conflicts.add(agent_id)
        
        # Vertex conflicts
        position_map = {}
        for agent_id, pos in new_positions.items():
            if pos in position_map:
                # Conflict!
                vertex_conflicts.add(agent_id)
                vertex_conflicts.add(position_map[pos])
            else:
                position_map[pos] = agent_id
        
        # Edge conflicts (swapping)
        for agent_i in range(self.num_agents):
            for agent_j in range(agent_i + 1, self.num_agents):
                old_i = old_positions[agent_i]
                new_i = new_positions[agent_i]
                old_j = old_positions[agent_j]
                new_j = new_positions[agent_j]
                
                # Check swap
                if old_i == new_j and old_j == new_i:
                    edge_conflicts.add(agent_i)
                    edge_conflicts.add(agent_j)
        
        return vertex_conflicts, edge_conflicts
    
    def _compute_rra_instances(self):
        """Pre-compute RRA* cho tất cả agents"""
        self.rra_instances = {}
        
        for agent_info in self.agents_info:
            agent_id = agent_info['id']
            goal_idx = agent_info['goal']
            goal_pos = self._idx_to_pos(goal_idx)
            
            rra = RRAStar(self.dimensions, self.obstacles)
            rra.compute(goal_pos)
            
            self.rra_instances[agent_id] = rra
    
    def _get_observations(self) -> Dict[int, Dict]:
        """
        Get observations cho tất cả agents
        
        Observation structure (Section 5.2):
        - channels: (6, fov_size, fov_size)
        - heuristic_vector: (4,)
        - deadlock_vector: (2,)
        - time_vector: (3,)
        """
        observations = {}
        
        for agent_id in range(self.num_agents):
            if self.agent_done[agent_id]:
                observations[agent_id] = self._get_dummy_observation()
            else:
                observations[agent_id] = self._get_agent_observation(agent_id)
        
        return observations
    
    def _get_agent_observation(self, agent_id: int) -> Dict:
        """
        Get observation cho specific agent
        
        Section 5.2: Observation space
        """
        pos = self.agent_positions[agent_id]
        
        # Get FOV positions
        fov_positions = self._get_fov_positions(pos)
        
        # Initialize channels
        agents_channel = np.zeros((self.fov_size, self.fov_size), dtype=np.float32)
        obstacles_channel = np.zeros((self.fov_size, self.fov_size), dtype=np.float32)
        subgoal_channel = np.zeros((self.fov_size, self.fov_size), dtype=np.float32)
        history_channels = [np.zeros((self.fov_size, self.fov_size), dtype=np.float32) 
                           for _ in range(3)]
        
        # Fill channels
        for fov_r in range(self.fov_size):
            for fov_c in range(self.fov_size):
                world_pos = fov_positions[(fov_r, fov_c)]
                
                if world_pos is None:
                    # Outside map - treat as obstacle
                    obstacles_channel[fov_r, fov_c] = 1.0
                    continue
                
                # Obstacles
                if world_pos in self.obstacles:
                    obstacles_channel[fov_r, fov_c] = 1.0
                
                # Other agents (excluding self)
                for other_id, other_pos in self.agent_positions.items():
                    if other_id != agent_id and other_pos == world_pos:
                        agents_channel[fov_r, fov_c] = 1.0
                
                # History (t-1, t-2, t-3)
                history_list = list(self.position_history[agent_id])
                hist_len = len(history_list)
                
                for hist_idx in range(min(3, hist_len - 1)):
                    if hist_idx + 1 < hist_len:
                        hist_pos = history_list[-(hist_idx + 2)]
                        if hist_pos == world_pos:
                            history_channels[hist_idx][fov_r, fov_c] = 1.0
        
        # Subgoal (position trong FOV gần goal nhất)
        rra = self.rra_instances[agent_id]
        valid_fov_world = {p for p in fov_positions.values() if p is not None}
        subgoal = rra.get_subgoal(pos, valid_fov_world)
        
        if subgoal is not None:
            for fov_pos, world_pos in fov_positions.items():
                if world_pos == subgoal:
                    subgoal_channel[fov_pos] = 1.0
                    break
        
        # Stack channels
        channels = np.stack([
            agents_channel,
            obstacles_channel,
            subgoal_channel,
            history_channels[0],
            history_channels[1],
            history_channels[2]
        ], axis=0)
        
        heuristic_vector = rra.get_heuristic_vector(pos)
        
        deadlock_vector = self._compute_deadlock_vector(agent_id)
        
        time_vector = self._compute_time_vector(agent_id)
        
        return {
            'channels': channels,
            'heuristic_vector': heuristic_vector,
            'deadlock_vector': deadlock_vector,
            'time_vector': time_vector
        }
    
    def _get_fov_positions(self, center: Tuple[int, int]) -> Dict[Tuple[int, int], Optional[Tuple[int, int]]]:
        """Get mapping từ FOV coordinates -> world coordinates"""
        center_r, center_c = center
        positions = {}
        
        for fov_r in range(self.fov_size):
            for fov_c in range(self.fov_size):
                dr = fov_r - self.fov_radius
                dc = fov_c - self.fov_radius
                
                world_r = center_r + dr
                world_c = center_c + dc
                
                if 0 <= world_r < self.rows and 0 <= world_c < self.cols:
                    positions[(fov_r, fov_c)] = (world_r, world_c)
                else:
                    positions[(fov_r, fov_c)] = None
        
        return positions
    
    def _compute_deadlock_vector(self, agent_id: int) -> np.ndarray:
        """
        Compute deadlock detection vector [stagnation, oscillation]
        
        Dùng oscillation_positions đã update trong step()
        """
        vector = np.zeros(2, dtype=np.float32)
        
        recent_positions = list(self.position_history[agent_id])[-3:]
        if len(set(recent_positions)) == 1:
            vector[0] = 1.0
        
        if len(self.oscillation_positions[agent_id]) >= 4:
            positions = list(self.oscillation_positions[agent_id])
            if positions[0] == positions[2] and positions[1] == positions[3]:
                vector[1] = 1.0
        
        return vector
    
    def _compute_time_vector(self, agent_id: int) -> np.ndarray:
        """
        Compute time vector dựa trên predicted arrival time
        
        Paper Equation (7):
        predicted_arrival = time_elapsed + shortest_path_remaining
        """
        agent_info = self.agents_info[agent_id]
        et = agent_info['et']
        lt = agent_info['lt']
        
        # Get shortest path remaining
        pos = self.agent_positions[agent_id]
        rra = self.rra_instances[agent_id]
        dist_remaining = rra.get_distance(pos)
        
        if dist_remaining is None:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        
        predicted_arrival = self.current_step + dist_remaining
        
        vector = np.zeros(3, dtype=np.float32)
        
        if predicted_arrival <= et:
            vector[0] = 1.0
        elif predicted_arrival < lt:
            vector[1] = (lt - predicted_arrival) / (lt - et)
        else:
            vector[2] = 1.0
        
        return vector
    
    def _compute_reward(self, 
                       agent_id: int, 
                       old_pos: Tuple[int, int], 
                       new_pos: Tuple[int, int],
                       has_conflict: bool) -> float:
        reward = 0.0
        
        agent_info = self.agents_info[agent_id]
        goal_idx = agent_info['goal']
        goal_pos = self._idx_to_pos(goal_idx)
        et = agent_info['et']
        lt = agent_info['lt']
        
        # ============================================
        # CHECK NẾU ĐẾN GOAL
        # ============================================
        
        if new_pos == goal_pos:
            arrival_time = self.current_step
            cs = self._compute_customer_satisfaction(arrival_time, et, lt)
            
            reward = self.REWARDS['goal_cs_multiplier'] * cs + self.REWARDS['goal_base']
            return reward
        
        # ============================================
        # MOVEMENT REWARDS (hướng về goal)
        # ============================================
        
        rra = self.rra_instances[agent_id]
        old_dist = rra.get_distance(old_pos)
        new_dist = rra.get_distance(new_pos)
        
        if new_dist is not None and old_dist is not None:
            if new_dist < old_dist:
                reward += self.REWARDS['move_closer']  # Table 4, Row 1
            elif new_dist > old_dist:
                reward += self.REWARDS['move_away']    # Table 4, Row 2
        
        if has_conflict:
            reward += self.REWARDS['collision']  # Table 4, Row 3
        
        # ============================================
        # DEADLOCK PENALTIES
        # ============================================
        
        if old_pos == new_pos and new_pos != goal_pos:
            # Stayed in place (stagnation)
            self.stagnation_count[agent_id] += 1
            n = self.stagnation_count[agent_id]
            alpha = 1.0
            # Table 4, Row 4: -0.175 * α^(n-1)
            reward += self.REWARDS['stay_base'] * (alpha ** (n - 1))
        else:
            self.stagnation_count[agent_id] = 0
        
        # Oscillation penalty (đã detect trong deadlock_vector)
        if len(self.oscillation_positions[agent_id]) >= 4:
            positions = list(self.oscillation_positions[agent_id])
            if positions[0] == positions[2] and positions[1] == positions[3]:
                reward += self.REWARDS['oscillation']  # Table 4, Row 5
        
        # Predicted arrival
        dist_remaining = rra.get_distance(new_pos)
        if dist_remaining is not None:
            predicted_arrival = self.current_step + dist_remaining
            
            if predicted_arrival > lt:
                lateness = (predicted_arrival - lt) / (lt - et) if (lt - et) > 0 else 1.0
                reward -= 0.01 * lateness  
        
        return reward
    
    def _compute_customer_satisfaction(self, arrival_time: int, et: int, lt: int) -> float:
        """
        Customer Satisfaction (Equation 1)
        
        cs_i = 1                    if τ_i ≤ et_i
        cs_i = (lt_i - τ_i)/(lt_i - et_i)  if et_i < τ_i < lt_i
        cs_i = 0                    if τ_i ≥ lt_i
        """
        if arrival_time <= et:
            return 1.0
        elif arrival_time < lt:
            return (lt - arrival_time) / (lt - et)
        else:
            return 0.0
    
    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """Check nếu position valid"""
        r, c = pos
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return False
        if pos in self.obstacles:
            return False
        return True
    
    def _idx_to_pos(self, idx: int) -> Tuple[int, int]:
        """Convert flat index to (row, col)"""
        return (idx // self.cols, idx % self.cols)
    
    def _pos_to_idx(self, pos: Tuple[int, int]) -> int:
        """Convert (row, col) to flat index"""
        r, c = pos
        return r * self.cols + c
    
    def _get_dummy_observation(self) -> Dict:
        """Return dummy observation cho done agents"""
        return {
            'channels': np.zeros((6, self.fov_size, self.fov_size), dtype=np.float32),
            'heuristic_vector': np.zeros(4, dtype=np.float32),
            'deadlock_vector': np.zeros(2, dtype=np.float32),
            'time_vector': np.zeros(3, dtype=np.float32)
        }
    
    # ============================================
    # HELPER METHODS CHO NETWORK ACCESS
    # ============================================
    
    def get_agent_positions(self) -> np.ndarray:
        """Get positions cho tất cả agents (cho communication)"""
        positions = np.zeros((self.num_agents, 2), dtype=np.int32)
        for agent_id in range(self.num_agents):
            r, c = self.agent_positions[agent_id]
            positions[agent_id] = [r, c]
        return positions
    
    def get_goal_positions(self) -> np.ndarray:
        """Get goal positions cho tất cả agents"""
        positions = np.zeros((self.num_agents, 2), dtype=np.int32)
        for agent_id in range(self.num_agents):
            goal_idx = self.agents_info[agent_id]['goal']
            r, c = self._idx_to_pos(goal_idx)
            positions[agent_id] = [r, c]
        return positions
    
    def get_agent_done(self) -> np.ndarray:
        """Get done flags cho tất cả agents"""
        done = np.zeros(self.num_agents, dtype=bool)
        for agent_id in range(self.num_agents):
            done[agent_id] = self.agent_done[agent_id]
        return done
    
    def get_rra_instances(self) -> Dict[int, RRAStar]:
        """Get RRA* instances (cho priority computation)"""
        return self.rra_instances
    
    def get_collision_rate(self) -> float:
        """
        Get collision rate (cho metrics)
        
        Returns:
            Collision rate = collisions / total_actions
        """
        if self.total_actions == 0:
            return 0.0
        return self.collision_count / self.total_actions
    
    def render(self):
        """Simple text rendering (for debugging)"""
        grid = [[' ' for _ in range(self.cols)] for _ in range(self.rows)]
        
        # Draw obstacles
        for r, c in self.obstacles:
            grid[r][c] = '█'
        
        # Draw agents
        for agent_id, (r, c) in self.agent_positions.items():
            if self.agent_done[agent_id]:
                grid[r][c] = '✓'  # Done agent
            else:
                grid[r][c] = str(agent_id)
        
        # Draw goals
        for agent_info in self.agents_info:
            goal_pos = self._idx_to_pos(agent_info['goal'])
            r, c = goal_pos
            if grid[r][c] == ' ':
                grid[r][c] = 'G'
        
        # Print
        print(f"\nStep {self.current_step}/{self.max_steps}")
        print("+" + "-" * self.cols + "+")
        for row in grid:
            print("|" + "".join(row) + "|")
        print("+" + "-" * self.cols + "+")
        
        # Stats
        done_count = sum(self.agent_done.values())
        print(f"Agents done: {done_count}/{self.num_agents}")
        print(f"Collisions: {self.collision_count}")


