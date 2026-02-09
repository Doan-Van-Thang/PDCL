# pdcl/core/rra_star.py
"""
RRA* (Reverse Resumable A*) - Appendix A của paper

CRITICAL IMPORTANCE:
- Tính shortest distance từ goal về tất cả positions
- Dùng cho: Subgoal, Heuristic vector, Time vector

Paper references:
- Appendix A: RRA* algorithm
- Section 5.2: Observation space (subgoal, heuristic vector)
- Section 5.6.1: Priority computation (Equation 12)
- Equation (12): p^t_ij = c^t_j / l^t_j
  → l^t_j = RRA* distance, KHÔNG PHẢI Manhattan!

"""

import numpy as np
from typing import Dict, Tuple, Set, Optional, List
import heapq
from collections import defaultdict


class RRAStar:
    """
    Reverse Resumable A* theo Appendix A
    
    Pre-compute shortest distances từ goal position.
    Có thể resume để explore thêm positions.
    
    CRITICAL USAGE:
    1. Subgoal generation (Section 5.2)
    2. Heuristic vector (Section 5.2) 
    3. Time vector computation (Equation 7)
    4. **PRIORITY COMPUTATION (Equation 12)** ← QUAN TRỌNG NHẤT!
    """
    
    def __init__(self, dimensions: Tuple[int, int], obstacles: Set[Tuple[int, int]]):
        """
        Args:
            dimensions: (rows, cols) của map
            obstacles: Set các vị trí obstacles
        """
        self.rows, self.cols = dimensions
        self.obstacles = obstacles
        
        self.distance_map: Dict[Tuple[int, int], int] = {}
        
        self.parent_map: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {}
        
        self.open_set: List[Tuple[int, Tuple[int, int]]] = []
        self.closed_set: Set[Tuple[int, int]] = set()
        self.g_scores: Dict[Tuple[int, int], int] = {}
        
        self.goal: Optional[Tuple[int, int]] = None
        
        self.fully_computed = False
    
    def compute(self, goal: Tuple[int, int], max_distance: Optional[int] = None):
        self.goal = goal
        self.fully_computed = False
        
        # Reset structures
        self.distance_map.clear()
        self.parent_map.clear()
        self.open_set.clear()
        self.closed_set.clear()
        self.g_scores.clear()
        
        # Initialize từ goal
        self.g_scores[goal] = 0
        self.distance_map[goal] = 0
        self.parent_map[goal] = None
        
        # Thêm goal vào open set
        heapq.heappush(self.open_set, (0, goal))
        
        # Không dùng heuristic vì reverse search
        while self.open_set:
            current_f, current_pos = heapq.heappop(self.open_set)
            
            # Skip nếu đã explored
            if current_pos in self.closed_set:
                continue
            
            # Add to closed set
            self.closed_set.add(current_pos)
            
            current_g = self.g_scores[current_pos]
            
            # Dừng nếu đạt max distance
            if max_distance is not None and current_g >= max_distance:
                continue
            
            # Explore neighbors (4-connected)
            for neighbor in self._get_neighbors(current_pos):
                if neighbor in self.closed_set:
                    continue
                
                tentative_g = current_g + 1
                
                # Update nếu tìm thấy better path
                if neighbor not in self.g_scores or tentative_g < self.g_scores[neighbor]:
                    self.g_scores[neighbor] = tentative_g
                    self.distance_map[neighbor] = tentative_g
                    self.parent_map[neighbor] = current_pos
                    
                    # f_score = g_score (BFS trong RRA*)
                    # Không cần heuristic vì reverse search
                    f_score = tentative_g
                    heapq.heappush(self.open_set, (f_score, neighbor))
        
        if max_distance is None:
            self.fully_computed = True
    
    def resume(self, target_positions: Set[Tuple[int, int]]):
        """
        Resume search để ensure target positions được explored
        
        Args:
            target_positions: Set positions cần explore
        """
        if self.goal is None:
            raise RuntimeError("Phải gọi compute() trước khi resume()")
        
        missing = target_positions - self.closed_set
        
        if not missing:
            return  # Tất cả đã computed
        
        missing = {pos for pos in missing if self._is_valid(pos)}
        
        if not missing:
            return
        
        while self.open_set and missing:
            current_f, current_pos = heapq.heappop(self.open_set)
            
            if current_pos in self.closed_set:
                continue
            
            self.closed_set.add(current_pos)
            
            if current_pos in missing:
                missing.remove(current_pos)
            
            current_g = self.g_scores[current_pos]
            
            # Explore neighbors
            for neighbor in self._get_neighbors(current_pos):
                if neighbor in self.closed_set:
                    continue
                
                tentative_g = current_g + 1
                
                if neighbor not in self.g_scores or tentative_g < self.g_scores[neighbor]:
                    self.g_scores[neighbor] = tentative_g
                    self.distance_map[neighbor] = tentative_g
                    self.parent_map[neighbor] = current_pos
                    
                    f_score = tentative_g
                    heapq.heappush(self.open_set, (f_score, neighbor))
    
    def get_distance(self, pos: Tuple[int, int]) -> Optional[int]:
        """
        Lấy shortest distance từ position đến goal
        
        ✅ CRITICAL: Đây là l^t_j trong Equation (12)!
        Dùng cho priority computation: p^t_ij = c^t_j / l^t_j
        
        Returns:
            Distance hoặc None nếu không reachable/chưa computed
        """
        if pos not in self.distance_map:
            if not self.fully_computed:
                self.resume({pos})
            
            if pos not in self.distance_map:
                return None
        
        return self.distance_map.get(pos)
    
    def get_subgoal(self, current_pos: Tuple[int, int], 
                    fov_positions: Set[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        """
        Lấy subgoal position trong FOV (position gần goal nhất)
        
        Paper Section 5.2: "The subgoal positions are set to 1, 
        while non-subgoal positions are set to 0"
        
        Args:
            current_pos: Vị trí hiện tại của agent
            fov_positions: Set positions trong FOV (đã lọc valid)
        
        Returns:
            Subgoal position hoặc None
        """
        self.resume(fov_positions)
        
        best_pos = None
        best_dist = float('inf')
        
        for pos in fov_positions:
            dist = self.get_distance(pos)
            if dist is not None and dist < best_dist:
                best_dist = dist
                best_pos = pos
        
        return best_pos
    
    def get_heuristic_vector(self, pos: Tuple[int, int]) -> np.ndarray:
        """
        Lấy 4-dimensional heuristic vector [up, down, left, right]
        
        Paper Section 5.2: "The four-dimensional heuristic vector v_h signifies 
        the adjacent position nearest to the agent's goal position"
        
        ✅ CRITICAL: Dùng RRA* distance, KHÔNG dùng Manhattan!
        
        Returns:
            Array shape (4,) với 1 cho direction(s) tốt nhất
        """
        # Get 4 neighbors
        r, c = pos
        neighbors = {
            'up': (r - 1, c),
            'down': (r + 1, c),
            'left': (r, c - 1),
            'right': (r, c + 1)
        }
        
        valid_neighbors = {d: p for d, p in neighbors.items() if self._is_valid(p)}
        if valid_neighbors:
            self.resume(set(valid_neighbors.values()))
        
        # Get distances cho valid neighbors
        distances = {}
        for direction, neighbor_pos in neighbors.items():
            if self._is_valid(neighbor_pos):
                dist = self.get_distance(neighbor_pos)
                if dist is not None:
                    distances[direction] = dist
        
        if not distances:
            return np.zeros(4, dtype=np.float32)
        
        # Find minimum distance
        min_dist = min(distances.values())
        
        # Create vector (1 cho directions với min distance)
        vector = np.zeros(4, dtype=np.float32)
        direction_order = ['up', 'down', 'left', 'right']
        
        for i, direction in enumerate(direction_order):
            if direction in distances and distances[direction] == min_dist:
                vector[i] = 1.0
        
        return vector
    
    def get_path_to_goal(self, start: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """
        Reconstruct path từ start đến goal
        
        ✅ OPTIONAL: Dùng cho debugging hoặc visualization
        
        Args:
            start: Start position
        
        Returns:
            Path as list of positions, hoặc None nếu không reachable
        """
        # Check if start reachable
        if self.get_distance(start) is None:
            return None
        
        # Reconstruct path từ parent_map
        path = []
        current = start
        
        while current != self.goal:
            path.append(current)
            current = self.parent_map.get(current)
            
            if current is None:
                return None  
        
        path.append(self.goal)
        return path
    
    def _get_neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        Lấy valid neighboring positions (4-connected)
        
        ✅ CRITICAL: Chỉ return valid neighbors (in bounds, not obstacles)
        """
        r, c = pos
        neighbors = []
        
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            new_pos = (r + dr, c + dc)
            if self._is_valid(new_pos):
                neighbors.append(new_pos)
        
        return neighbors
    
    def _is_valid(self, pos: Tuple[int, int]) -> bool:
        """
        Check nếu position valid
        
        ✅ CRITICAL: Must check bounds AND obstacles!
        """
        r, c = pos
        
        # Check bounds
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return False
        
        # Check obstacles
        if pos in self.obstacles:
            return False
        
        return True
    
    def get_distance_map_array(self) -> np.ndarray:
        """
        Export distance map as 2D numpy array
        
        Useful for visualization and debugging.
        
        Returns:
            Array shape (rows, cols) với distances
            -1 cho unreachable/uncomputed positions
        """
        distance_array = np.full((self.rows, self.cols), -1, dtype=np.int32)
        
        for (r, c), dist in self.distance_map.items():
            distance_array[r, c] = dist
        
        return distance_array
    
    def is_reachable(self, pos: Tuple[int, int]) -> bool:
        """
        Check nếu position reachable từ goal
        
        Args:
            pos: Position to check
        
        Returns:
            True nếu có path từ pos đến goal
        """
        dist = self.get_distance(pos)
        return dist is not None
    
    def get_all_reachable_positions(self) -> Set[Tuple[int, int]]:
        """
        Get tất cả positions reachable từ goal
        
        ✅ USEFUL: Để check well-formedness của DA-MAPF instance
        
        Returns:
            Set of reachable positions
        """
        if not self.fully_computed:
            self.compute(self.goal)
        
        return set(self.distance_map.keys())
    
    def get_statistics(self) -> Dict:
        """
        Get statistics về RRA* computation
        
        Returns:
            Dict với stats
        """
        return {
            'goal': self.goal,
            'computed_positions': len(self.distance_map),
            'closed_positions': len(self.closed_set),
            'open_set_size': len(self.open_set),
            'fully_computed': self.fully_computed,
            'max_distance': max(self.distance_map.values()) if self.distance_map else 0
        }

def precompute_all_rra_star(dimensions: Tuple[int, int],
                            obstacles: Set[Tuple[int, int]],
                            goals: List[Tuple[int, int]]) -> Dict[Tuple[int, int], RRAStar]:
    """
    Pre-compute RRA* cho multiple goals
    
    Useful cho scenarios với nhiều agents.
    
    Args:
        dimensions: Map dimensions
        obstacles: Obstacle set
        goals: List of goal positions
    
    Returns:
        Dict {goal_position: RRAStar instance}
    """
    rra_map = {}
    
    for goal in goals:
        rra = RRAStar(dimensions, obstacles)
        rra.compute(goal)  
        rra_map[goal] = rra
    
    return rra_map


def visualize_distance_map(rra: RRAStar, 
                           agent_pos: Optional[Tuple[int, int]] = None,
                           show_subgoal: bool = True):
    """
    Visualize RRA* distance map (for debugging)
    
    Args:
        rra: RRAStar instance
        agent_pos: Current agent position (optional)
        show_subgoal: Show subgoal if agent_pos provided
    """
    import matplotlib.pyplot as plt
    
    distance_array = rra.get_distance_map_array()
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot distance map
    im = ax.imshow(distance_array, cmap='viridis', interpolation='nearest')
    plt.colorbar(im, ax=ax, label='Distance to Goal')
    
    # Mark goal
    if rra.goal:
        gr, gc = rra.goal
        ax.plot(gc, gr, 'r*', markersize=20, label='Goal')
    
    # Mark agent
    if agent_pos:
        ar, ac = agent_pos
        ax.plot(ac, ar, 'wo', markersize=15, label='Agent')
        
        # Show subgoal
        if show_subgoal:
            # Get FOV
            fov_radius = 4  # 9x9 FOV
            fov_positions = set()
            for dr in range(-fov_radius, fov_radius + 1):
                for dc in range(-fov_radius, fov_radius + 1):
                    pos = (ar + dr, ac + dc)
                    if rra._is_valid(pos):
                        fov_positions.add(pos)
            
            subgoal = rra.get_subgoal(agent_pos, fov_positions)
            if subgoal:
                sr, sc = subgoal
                ax.plot(sc, sr, 'g^', markersize=15, label='Subgoal')
    
    ax.set_title('RRA* Distance Map')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()