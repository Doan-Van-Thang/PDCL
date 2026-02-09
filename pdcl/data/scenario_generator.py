# pdcl/data/scenario_generator.py
"""
Sinh scenarios cho training theo Algorithm 3
Đảm bảo well-formed (Definition 1)
"""

import yaml
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Set, Optional
from collections import deque


class ScenarioGenerator:
    """
    Generator cho DA-MAPF scenarios
    
    Theo paper Section 3.1:
    - Mỗi agent có time window [et_i, lt_i]
    - Well-formed: lt_i >= shortest_path_length (Definition 1, C3)
    """
    
    def __init__(self, map_path: str, seed: Optional[int] = None):
        """
        Args:
            map_path: Đường dẫn file YAML map
            seed: Random seed
        """
        self.map_path = Path(map_path)
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
        
        # Load map
        with open(map_path, 'r') as f:
            map_data = yaml.safe_load(f)
        
        self.rows, self.cols = map_data['map']['dimensions']
        self.obstacles = set(tuple(obs) for obs in map_data['map']['obstacles'])
        
        # Compute free cells
        self.free_cells = []
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) not in self.obstacles:
                    self.free_cells.append((r, c))
        
        print(f"✓ Loaded map: {self.map_path.name}")
        print(f"  Dimensions: {self.rows}×{self.cols}")
        print(f"  Obstacles: {len(self.obstacles)}")
        print(f"  Free cells: {len(self.free_cells)}")
    
    def generate_scenarios(
        self,
        num_scenarios: int,
        num_agents: int,
        output_dir: str,
        min_distance: int = 5,
        et_buffer: float = 1.2,
        lt_buffer: float = 2.0
    ) -> List[str]:
        """
        Sinh nhiều scenarios
        
        Args:
            num_scenarios: Số scenarios cần sinh
            num_agents: Số agents mỗi scenario
            output_dir: Thư mục lưu
            min_distance: Khoảng cách tối thiểu start-goal
            et_buffer: Hệ số cho earliest time (et = shortest * buffer)
            lt_buffer: Hệ số cho latest time (lt = shortest * buffer)
        
        Returns:
            List đường dẫn files đã lưu
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = []
        
        for i in range(num_scenarios):
            # Generate agents với well-formed check
            agents = self._generate_agents(
                num_agents, min_distance, et_buffer, lt_buffer
            )
            
            if len(agents) < num_agents:
                print(f"⚠ Scenario {i}: Chỉ sinh được {len(agents)}/{num_agents} agents")
                continue
            
            # Create scenario dict
            scenario = {
                'map': {
                    'dimensions': [self.rows, self.cols],
                    'obstacles': [list(obs) for obs in self.obstacles]
                },
                'agents': agents
            }
            
            # Save
            filename = f'scenario_{i:04d}.yaml'
            filepath = output_path / filename
            
            with open(filepath, 'w') as f:
                yaml.dump(scenario, f, sort_keys=False)
            
            saved_files.append(str(filepath))
            
            if (i + 1) % 100 == 0:
                print(f"  Generated {i + 1}/{num_scenarios}...")
        
        print(f"✓ Saved {len(saved_files)} scenarios to {output_dir}")
        return saved_files
    
    def _generate_agents(
        self,
        num_agents: int,
        min_distance: int,
        et_buffer: float,
        lt_buffer: float
    ) -> List[Dict]:
        """
        Sinh agents với well-formed check
        
        Well-formed condition (Definition 1, C3):
        - lt >= shortest_path_length
        """
        agents = []
        used_starts = set()
        used_goals = set()
        
        for agent_id in range(num_agents):
            max_attempts = 1000
            
            for attempt in range(max_attempts):
                # Random start và goal
                start_pos = tuple(self.free_cells[np.random.randint(len(self.free_cells))])
                goal_pos = tuple(self.free_cells[np.random.randint(len(self.free_cells))])
                
                # Kiểm tra điều kiện cơ bản
                if start_pos == goal_pos:
                    continue
                if start_pos in used_starts or start_pos in used_goals:
                    continue
                if goal_pos in used_starts or goal_pos in used_goals:
                    continue
                
                # Kiểm tra khoảng cách Manhattan
                manhattan = abs(start_pos[0] - goal_pos[0]) + abs(start_pos[1] - goal_pos[1])
                if manhattan < min_distance:
                    continue
                
                # Tính shortest path bằng BFS
                shortest_len = self._bfs_shortest_path(start_pos, goal_pos)
                
                if shortest_len is None:
                    continue  # Không có đường đi
                
                # Tính time window
                et = int(shortest_len * et_buffer)
                lt = int(shortest_len * lt_buffer)
                
                # CRITICAL: Well-formed check (C3)
                if lt < shortest_len:
                    lt = shortest_len + max(3, shortest_len // 4)
                
                # Đảm bảo et < lt
                if et >= lt:
                    et = max(shortest_len, lt - max(3, shortest_len // 4))
                
                # Final check
                if lt < shortest_len:
                    continue
                
                # Convert to flattened index
                start_idx = start_pos[0] * self.cols + start_pos[1]
                goal_idx = goal_pos[0] * self.cols + goal_pos[1]
                
                # Create agent dict (format từ paper)
                agent = {
                    'id': agent_id,
                    'start': start_idx,
                    'goal': goal_idx,
                    'et': et,
                    'lt': lt,
                    # Metadata (không dùng trong training)
                    '_start_pos': list(start_pos),
                    '_goal_pos': list(goal_pos),
                    '_shortest': shortest_len
                }
                
                agents.append(agent)
                used_starts.add(start_pos)
                used_goals.add(goal_pos)
                
                break
            else:
                print(f"⚠ Agent {agent_id}: Không thể sinh well-formed agent")
        
        return agents
    
    def _bfs_shortest_path(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[int]:
        """
        Tính shortest path bằng BFS
        
        Returns:
            Path length hoặc None nếu không có đường
        """
        queue = deque([(start, 0)])
        visited = {start}
        
        while queue:
            pos, dist = queue.popleft()
            
            if pos == goal:
                return dist
            
            # 4-connected neighbors
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                new_pos = (pos[0] + dr, pos[1] + dc)
                
                # Check valid
                if (0 <= new_pos[0] < self.rows and 
                    0 <= new_pos[1] < self.cols and
                    new_pos not in self.obstacles and
                    new_pos not in visited):
                    
                    visited.add(new_pos)
                    queue.append((new_pos, dist + 1))
        
        return None  # Không có đường đi


def load_scenario(filepath: str) -> Dict:
    """
    Load scenario từ YAML file
    
    Args:
        filepath: Path to scenario YAML file
    
    Returns:
        Scenario dict with 'map' and 'agents'
    """
    with open(filepath, 'r') as f:
        scenario = yaml.safe_load(f)
    
    return scenario