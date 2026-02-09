# pdcl/evaluation/benchmark_runner.py
"""
Benchmark Runner - Generate test scenarios theo paper Table 5

Paper Section 6:
- 4 benchmark maps
- 1000 test cases per map
- Agent counts: 10, 30, 50, 70
"""

import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
from collections import deque
from tqdm import tqdm


class BenchmarkScenarioGenerator:
    """
    Generate test scenarios cho evaluation
    
    Paper Table 5: Map sets
    - Random-64-64-10: 64×64, obstacle density 0.1
    - Random-64-64-20: 64×64, obstacle density 0.2
    - Warehouse-34-34-2-2-1: 34×34, obstacle density 0.419
    - Warehouse-34-34-3-2-1: 34×34, obstacle density 0.476
    """
    
    def __init__(self, map_path: str, seed: Optional[int] = None):
        """
        Args:
            map_path: Path to map YAML file
            seed: Random seed for reproducibility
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
        
        print(f"✅ Loaded map: {self.map_path.name}")
        print(f"   Dimensions: {self.rows}×{self.cols}")
        print(f"   Obstacles: {len(self.obstacles)} ({len(self.obstacles)/(self.rows*self.cols):.1%})")
        print(f"   Free cells: {len(self.free_cells)}")
    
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
        Generate test scenarios
        
        Args:
            num_scenarios: Number of scenarios (paper uses 1000)
            num_agents: Number of agents (10, 30, 50, 70)
            output_dir: Output directory
            min_distance: Minimum start-goal distance
            et_buffer: ET = shortest_path * buffer
            lt_buffer: LT = shortest_path * buffer
        
        Returns:
            List of saved file paths
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = []
        
        print(f"\n{'='*60}")
        print(f"Generating {num_scenarios} scenarios with {num_agents} agents")
        print(f"{'='*60}")
        
        for i in tqdm(range(num_scenarios), desc="Generating"):
            agents = self._generate_agents(
                num_agents, min_distance, et_buffer, lt_buffer
            )
            
            if len(agents) < num_agents:
                print(f"⚠️ Scenario {i}: Only generated {len(agents)}/{num_agents} agents")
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
            filename = f'test_{i:04d}.yaml'
            filepath = output_path / filename
            
            with open(filepath, 'w') as f:
                yaml.dump(scenario, f, sort_keys=False)
            
            saved_files.append(str(filepath))
        
        print(f"\n✅ Generated {len(saved_files)} scenarios")
        print(f"   Saved to: {output_dir}")
        
        return saved_files
    
    def _generate_agents(
        self,
        num_agents: int,
        min_distance: int,
        et_buffer: float,
        lt_buffer: float
    ) -> List[Dict]:
        """Generate agents with well-formed time windows"""
        agents = []
        used_starts = set()
        used_goals = set()
        
        max_attempts = 1000
        
        for agent_id in range(num_agents):
            for attempt in range(max_attempts):
                # Random start and goal
                start_pos = tuple(self.free_cells[np.random.randint(len(self.free_cells))])
                goal_pos = tuple(self.free_cells[np.random.randint(len(self.free_cells))])
                
                # Basic checks
                if start_pos == goal_pos:
                    continue
                if start_pos in used_starts or start_pos in used_goals:
                    continue
                if goal_pos in used_starts or goal_pos in used_goals:
                    continue
                
                # Check Manhattan distance
                manhattan = abs(start_pos[0] - goal_pos[0]) + abs(start_pos[1] - goal_pos[1])
                if manhattan < min_distance:
                    continue
                
                # Compute shortest path
                shortest_len = self._bfs_shortest_path(start_pos, goal_pos)
                
                if shortest_len is None:
                    continue
                
                # Compute time window
                et = int(shortest_len * et_buffer)
                lt = int(shortest_len * lt_buffer)
                
                # Well-formed check (Definition 1, C3)
                if lt < shortest_len:
                    lt = shortest_len + max(3, shortest_len // 4)
                
                if et >= lt:
                    et = max(shortest_len, lt - max(3, shortest_len // 4))
                
                # Final check
                if lt < shortest_len:
                    continue
                
                # Convert to flat index
                start_idx = start_pos[0] * self.cols + start_pos[1]
                goal_idx = goal_pos[0] * self.cols + goal_pos[1]
                
                # Create agent dict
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
                used_starts.add(start_pos)
                used_goals.add(goal_pos)
                
                break
        
        return agents
    
    def _bfs_shortest_path(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[int]:
        """BFS to compute shortest path length"""
        queue = deque([(start, 0)])
        visited = {start}
        
        while queue:
            pos, dist = queue.popleft()
            
            if pos == goal:
                return dist
            
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                new_pos = (pos[0] + dr, pos[1] + dc)
                
                if (0 <= new_pos[0] < self.rows and 
                    0 <= new_pos[1] < self.cols and
                    new_pos not in self.obstacles and
                    new_pos not in visited):
                    
                    visited.add(new_pos)
                    queue.append((new_pos, dist + 1))
        
        return None


def generate_all_benchmark_scenarios(
    map_dir: Path,
    output_dir: Path,
    agent_counts: List[int] = [10, 30, 50, 70],
    num_scenarios: int = 1000,
    seed: int = 42
):
    """
    Generate ALL benchmark scenarios theo paper
    
    Args:
        map_dir: Directory containing 4 benchmark maps
        output_dir: Output directory for test scenarios
        agent_counts: List of agent counts (default: [10, 30, 50, 70])
        num_scenarios: Number of scenarios per map per agent count
        seed: Random seed
    """
    benchmark_maps = [
        'random-64-64-10.yaml',
        'random-64-64-20.yaml',
        'warehouse-34-34-2-2-1.yaml',
        'warehouse-34-34-3-2-1.yaml'
    ]
    
    for map_name in benchmark_maps:
        map_path = map_dir / map_name
        
        if not map_path.exists():
            print(f"⚠️ Map not found: {map_name}")
            continue
        
        map_base = map_name.replace('.yaml', '')
        
        generator = BenchmarkScenarioGenerator(str(map_path), seed=seed)
        
        for num_agents in agent_counts:
            output_subdir = output_dir / map_base / f'agents_{num_agents}'
            
            generator.generate_scenarios(
                num_scenarios=num_scenarios,
                num_agents=num_agents,
                output_dir=str(output_subdir),
                min_distance=5
            )