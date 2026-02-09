# pdcl/core/da_cbs.py
"""
DA-CBS: Due-Aware Conflict-Based Search

Optimal search-based algorithm for DA-MAPF (Section 4.1)
Used as expert teacher for PDCL training (Algorithm 3)

Key features:
- Two-level search: CT (high) + A* (low)
- Optimize ACS instead of path length
- Complete and optimal for well-formed instances
"""

import heapq
import time
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
import numpy as np


class Constraint:
    """
    Constraint for CBS
    
    Types:
    - Vertex: (agent, vertex, timestep)
    - Edge: (agent, v1, v2, timestep)
    """
    
    def __init__(self, agent: int, vertex: Tuple[int, int], 
                 timestep: int, vertex2: Optional[Tuple[int, int]] = None):
        self.agent = agent
        self.vertex = vertex
        self.timestep = timestep
        self.vertex2 = vertex2  # For edge constraints
        
    @property
    def is_edge_constraint(self) -> bool:
        return self.vertex2 is not None
    
    def __repr__(self):
        if self.is_edge_constraint:
            return f"Edge({self.agent}, {self.vertex}->{self.vertex2}, t={self.timestep})"
        return f"Vertex({self.agent}, {self.vertex}, t={self.timestep})"


class CTNode:
    """
    Constraint Tree Node
    
    Contains:
    - constraints: Set of constraints
    - solution: Dict of agent paths
    - cost: -ACS (negative for minimization)
    """
    
    def __init__(self):
        self.constraints: List[Constraint] = []
        self.solution: Dict[int, List[Tuple[int, int]]] = {}
        self.cost: float = 0.0  
        
    def __lt__(self, other):
        return self.cost < other.cost


class DACBS:
    """
    DA-CBS Algorithm (Section 4.1, Algorithm in paper)
    
    Optimize Average Customer Satisfaction (ACS) instead of path length.
    
    Paper reference:
    - Section 3.1: Problem formulation
    - Section 4.1: DA-CBS algorithm
    - Equation (1): Customer satisfaction
    - Equation (2-3): ACS objective
    """
    
    def __init__(self, 
                 dimensions: Tuple[int, int],
                 obstacles: Set[Tuple[int, int]],
                 agents: List[Dict],
                 time_limit: float = 30.0):
        """
        Args:
            dimensions: (rows, cols)
            obstacles: Set of obstacle positions
            agents: List of agent dicts with 'start', 'goal', 'et', 'lt'
            time_limit: Time limit in seconds
        """
        self.rows, self.cols = dimensions
        self.obstacles = obstacles
        self.agents = agents
        self.num_agents = len(agents)
        self.time_limit = time_limit
        
        # Statistics
        self.nodes_expanded = 0
        self.search_time = 0.0
        
    def solve(self) -> Optional[Dict]:
        """
        Solve DA-MAPF instance
        
        Returns:
            Dict with:
            - 'paths': Dict[agent_id -> path]
            - 'acs': Average Customer Satisfaction
            - 'success': bool
            - 'nodes_expanded': int
            - 'time': float
        Or None if no solution found
        """
        start_time = time.time()
        
        # Initialize root CT node
        root = CTNode()
        
        # Find initial solution (without constraints)
        root.solution = self._find_initial_solution()
        if root.solution is None:
            return None
        
        # Compute cost (-ACS)
        root.cost = -self._compute_acs(root.solution)
        
        # Priority queue (min-heap by cost = -ACS)
        open_list = [root]
        self.nodes_expanded = 0
        
        while open_list:
            # Check time limit
            if time.time() - start_time > self.time_limit:
                print(f"⚠️ DA-CBS timeout after {self.time_limit}s")
                return None
            
            # Get node with best ACS (lowest -ACS)
            current = heapq.heappop(open_list)
            self.nodes_expanded += 1
            
            # Validate solution
            conflict = self._find_first_conflict(current.solution)
            
            if conflict is None:
                # Solution found!
                self.search_time = time.time() - start_time
                
                return {
                    'paths': current.solution,
                    'acs': -current.cost,
                    'success': True,
                    'nodes_expanded': self.nodes_expanded,
                    'time': self.search_time
                }
            
            # Generate child nodes by adding constraints
            children = self._generate_children(current, conflict)
            
            for child in children:
                heapq.heappush(open_list, child)
        
        # No solution found
        self.search_time = time.time() - start_time
        return None
    
    def _find_initial_solution(self) -> Optional[Dict[int, List[Tuple[int, int]]]]:
        """
        Find initial solution for all agents without constraints
        
        Returns:
            Dict {agent_id: path} or None if any agent cannot reach goal
        """
        solution = {}
        
        for agent_id, agent_info in enumerate(self.agents):
            start = self._idx_to_pos(agent_info['start'])
            goal = self._idx_to_pos(agent_info['goal'])
            
            path = self._low_level_search(agent_id, start, goal, [])
            
            if path is None:
                return None
            
            solution[agent_id] = path
        
        return solution
    
    def _low_level_search(self, 
                          agent_id: int,
                          start: Tuple[int, int],
                          goal: Tuple[int, int],
                          constraints: List[Constraint]) -> Optional[List[Tuple[int, int]]]:
        """
        A* search for single agent with constraints
        
        **CRITICAL DIFFERENCE từ standard CBS:**
        Cost metric = dissatisfaction (1 - cs_i), KHÔNG PHẢI timestep!
        
        Paper logic:
        - Minimize dissatisfaction = maximize customer satisfaction
        - Cost depends on arrival_time vs [et, lt] window
        - Agent có thể "wait" để arrive đúng et (không cần rush)
        
        Args:
            agent_id: Agent ID
            start: Start position
            goal: Goal position
            constraints: List of constraints for this agent
        
        Returns:
            Path as list of positions (with goal holds), or None if no path
        """
        agent_info = self.agents[agent_id]
        et = agent_info['et']
        lt = agent_info['lt']
        
        # Build constraint table for fast lookup
        vertex_constraints = defaultdict(set)  # {(pos, t): True}
        edge_constraints = defaultdict(set)    # {(pos1, pos2, t): True}
        
        for c in constraints:
            if c.agent == agent_id:
                if c.is_edge_constraint:
                    # Edge constraint: forbid (v1 -> v2) at timestep t
                    edge_constraints[(c.vertex, c.vertex2, c.timestep)] = True
                else:
                    vertex_constraints[(c.vertex, c.timestep)] = True
        
        # A* search với cost = dissatisfaction
        # State: (f, dissatisfaction_cost, h, position, timestep, path)
        h_start = self._heuristic(start, goal)
        
        # Initial cost = dissatisfaction if arrive at t=0
        init_cost = self._dissatisfaction_cost(0, et, lt)
        
        open_set = [(init_cost + h_start, init_cost, h_start, start, 0, [start])]
        closed_set = set()
        g_scores = {(start, 0): init_cost}  # {(pos, t): dissatisfaction_cost}
        
        # Max horizon để tránh vô hạn (lt + safety margin)
        max_horizon = lt + 10
        
        while open_set:
            f, g_cost, h, pos, t, path = heapq.heappop(open_set)
            
            # Goal check
            if pos == goal:
                # CRITICAL: Pad path với goal holds cho tới max_horizon
                # Để phát hiện conflicts với agents khác đi qua goal sau này
                padded_path = self._pad_path_with_goal_holds(path, goal, max_horizon)
                return padded_path
            
            state = (pos, t)
            if state in closed_set:
                continue
            closed_set.add(state)
            
            # Time limit check
            if t >= max_horizon:
                continue
            
            # Expand neighbors + wait action
            for next_pos in self._get_neighbors(pos) + [pos]:
                next_t = t + 1
                
                # Check vertex constraint
                if (next_pos, next_t) in vertex_constraints:
                    continue
                
                # Check edge constraint 
                edge_constraints_dict = defaultdict(set)
                for c in constraints:
                    if c.is_edge_constraint and c.agent == agent_id:
                        edge_constraints_dict[c.timestep].add((c.vertex, c.vertex2))

                if (pos, next_pos) in edge_constraints_dict[next_t]:
                    continue
                
                # Compute dissatisfaction cost for arriving at goal at next_t
                if next_pos == goal:
                    # Cost = dissatisfaction nếu arrive tại next_t
                    arrival_cost = self._dissatisfaction_cost(next_t, et, lt)
                else:
                    # Chưa về goal, cost tạm thời (sẽ update khi về goal)
                    # Dùng heuristic: assume arrive tại next_t + h_next
                    h_next = self._heuristic(next_pos, goal)
                    estimated_arrival = next_t + h_next
                    arrival_cost = self._dissatisfaction_cost(estimated_arrival, et, lt)
                
                # Check if already visited with better cost
                if (next_pos, next_t) in g_scores:
                    if g_scores[(next_pos, next_t)] <= arrival_cost:
                        continue
                
                g_scores[(next_pos, next_t)] = arrival_cost
                
                # Compute f-score
                h_next = self._heuristic(next_pos, goal)
                f_next = arrival_cost + h_next  # Small h weight
                
                new_path = path + [next_pos]
                heapq.heappush(open_set, (f_next, arrival_cost, h_next, next_pos, next_t, new_path))
        
        return None  # No path found
    
    def _dissatisfaction_cost(self, arrival_time: int, et: int, lt: int) -> float:
        """
        Dissatisfaction cost = 1 - cs
        
        Paper Equation (1):
        cs = 1                    if τ ≤ et
        cs = (lt - τ) / (lt - et) if et < τ < lt
        cs = 0                    if τ ≥ lt
        
        Dissatisfaction:
        dissatisfaction = 0                    if τ ≤ et (perfect!)
        dissatisfaction = (τ - et) / (lt - et) if et < τ < lt (gradual penalty)
        dissatisfaction = 1                    if τ ≥ lt (worst!)
        
        Returns:
            Float in [0, 1]
        """
        if arrival_time <= et:
            return 0.0  # Perfect satisfaction
        elif arrival_time < lt:
            # Linear penalty
            return (arrival_time - et) / (lt - et)
        else:
            return 1.0  # Complete dissatisfaction
    
    def _pad_path_with_goal_holds(self, 
                                   path: List[Tuple[int, int]], 
                                   goal: Tuple[int, int],
                                   max_horizon: int) -> List[Tuple[int, int]]:
        """
        Pad path with goal holds until max_horizon
        
        Critical cho CBS: Agent must stay at goal để phát hiện conflicts
        với agents khác đi qua goal position sau arrival_time.
        
        Args:
            path: Current path ending at goal
            goal: Goal position
            max_horizon: Max timestep
        
        Returns:
            Padded path
        """
        padded = path.copy()
        
        # Pad với goal position
        while len(padded) < max_horizon:
            padded.append(goal)
        
        return padded
    
    def _find_first_conflict(self, solution: Dict[int, List[Tuple[int, int]]]) -> Optional[Dict]:
        """
        Find first conflict in solution
        
        Kiểm tra conflicts trong toàn bộ horizon,
        bao gồm goal holds (agents staying at goal).
        
        Returns:
            Dict with:
            - 'type': 'vertex' or 'edge'
            - 'agents': List of conflicting agents
            - 'position': Position(s)
            - 'timestep': Timestep
        Or None if no conflict
        """
        # Get max path length (tất cả paths đã được padded)
        max_arrival = max(len(path) for path in solution.values())
        check_until = max_arrival + 10
        for t in range(check_until):
            # Vertex conflicts
            positions = {}
            for agent_id, path in solution.items():
                if t < len(path):
                    pos = path[t]
                    if pos in positions:
                        return {
                            'type': 'vertex',
                            'agents': [positions[pos], agent_id],
                            'position': pos,
                            'timestep': t
                        }
                    positions[pos] = agent_id
            
            if t > 0:
                for agent_i, path_i in solution.items():
                    if t < len(path_i):
                        for agent_j, path_j in solution.items():
                            if agent_i < agent_j and t < len(path_j):
                                pos_i_prev = path_i[t-1]
                                pos_i_curr = path_i[t]
                                pos_j_prev = path_j[t-1]
                                pos_j_curr = path_j[t]
                                
                                # Check swap: i goes prev->curr, j goes curr->prev
                                # Conflict at timestep t (not t-1)
                                if pos_i_prev == pos_j_curr and pos_i_curr == pos_j_prev:
                                    return {
                                        'type': 'edge',
                                        'agents': [agent_i, agent_j],
                                        'position': (pos_i_prev, pos_i_curr),
                                        'timestep': t  # Conflict happens AT timestep t
                                    }
        
        return None
    
    def _generate_children(self, node: CTNode, conflict: Dict) -> List[CTNode]:
        """
        Generate child CT nodes by adding constraints
        
        For each agent in conflict, create a child node with constraint.
        
        **CRITICAL:** Edge constraints phải đúng timestep logic:
        - Conflict detected at timestep t
        - Constraint forbids transition happening at t
        """
        children = []
        
        if conflict['type'] == 'vertex':
            # Vertex conflict: constrain each agent
            for agent_id in conflict['agents']:
                child = CTNode()
                child.constraints = node.constraints.copy()
                
                # Add vertex constraint
                c = Constraint(agent_id, conflict['position'], conflict['timestep'])
                child.constraints.append(c)
                
                # Replan for this agent
                agent_info = self.agents[agent_id]
                start = self._idx_to_pos(agent_info['start'])
                goal = self._idx_to_pos(agent_info['goal'])
                
                new_path = self._low_level_search(agent_id, start, goal, child.constraints)
                
                if new_path is not None:
                    # Copy solution and update
                    child.solution = node.solution.copy()
                    child.solution[agent_id] = new_path
                    
                    # Compute cost
                    child.cost = -self._compute_acs(child.solution)
                    
                    children.append(child)
        
        elif conflict['type'] == 'edge':
            # Edge conflict: constrain each agent
            agent_i, agent_j = conflict['agents']
            pos1, pos2 = conflict['position']
            t = conflict['timestep']  # Conflict happens AT timestep t
            
            # Child 1: constrain agent_i from making transition pos1->pos2 at t
            child1 = CTNode()
            child1.constraints = node.constraints.copy()
            c1 = Constraint(agent_i, pos1, t-1, pos2)
            child1.constraints.append(c1)
            
            agent_info = self.agents[agent_i]
            start = self._idx_to_pos(agent_info['start'])
            goal = self._idx_to_pos(agent_info['goal'])
            new_path = self._low_level_search(agent_i, start, goal, child1.constraints)
            
            if new_path is not None:
                child1.solution = node.solution.copy()
                child1.solution[agent_i] = new_path
                child1.cost = -self._compute_acs(child1.solution)
                children.append(child1)
            
            # Child 2: constrain agent_j from making transition pos2->pos1 at t
            child2 = CTNode()
            child2.constraints = node.constraints.copy()
            c2 = Constraint(agent_j, pos2, t-1, pos1)
            child2.constraints.append(c2)
            
            agent_info = self.agents[agent_j]
            start = self._idx_to_pos(agent_info['start'])
            goal = self._idx_to_pos(agent_info['goal'])
            new_path = self._low_level_search(agent_j, start, goal, child2.constraints)
            
            if new_path is not None:
                child2.solution = node.solution.copy()
                child2.solution[agent_j] = new_path
                child2.cost = -self._compute_acs(child2.solution)
                children.append(child2)
        
        return children
    
    def _compute_acs(self, solution: Dict[int, List[Tuple[int, int]]]) -> float:
        """
        Compute Average Customer Satisfaction (Equation 2)
        
        ACS = (1/m) * Σ cs_i
        
        where cs_i is computed via Equation (1)
        """
        total_cs = 0.0
        
        for agent_id, path in solution.items():
            agent_info = self.agents[agent_id]
            et = agent_info['et']
            lt = agent_info['lt']
            
            # Arrival time = path length - 1 (0-indexed)
            arrival_time = len(path) - 1
            
            # Compute CS (Equation 1)
            cs = self._compute_cs(arrival_time, et, lt)
            total_cs += cs
        
        acs = total_cs / self.num_agents
        return acs
    
    def _compute_cs(self, arrival_time: int, et: int, lt: int) -> float:
        """
        Customer Satisfaction (Equation 1)
        
        cs = 1                    if τ ≤ et
        cs = (lt - τ) / (lt - et) if et < τ < lt
        cs = 0                    if τ ≥ lt
        """
        if arrival_time <= et:
            return 1.0
        elif arrival_time < lt:
            return (lt - arrival_time) / (lt - et)
        else:
            return 0.0
    
    def _get_neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Get valid 4-connected neighbors"""
        r, c = pos
        neighbors = []
        
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            new_r, new_c = r + dr, c + dc
            
            if (0 <= new_r < self.rows and 
                0 <= new_c < self.cols and
                (new_r, new_c) not in self.obstacles):
                neighbors.append((new_r, new_c))
        
        return neighbors
    
    def _heuristic(self, pos: Tuple[int, int], goal: Tuple[int, int]) -> int:
        """Manhattan distance heuristic"""
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
    
    def _idx_to_pos(self, idx: int) -> Tuple[int, int]:
        """Convert flat index to (row, col)"""
        return (idx // self.cols, idx % self.cols)
    
    def _pos_to_idx(self, pos: Tuple[int, int]) -> int:
        """Convert (row, col) to flat index"""
        r, c = pos
        return r * self.cols + c


def run_dacbs_on_scenario(scenario: Dict, time_limit: float = 30.0) -> Optional[Dict]:
    """
    Helper function to run DA-CBS on a scenario
    
    Args:
        scenario: Scenario dict from YAML
        time_limit: Time limit in seconds
    
    Returns:
        DA-CBS solution dict or None
    """
    dimensions = tuple(scenario['map']['dimensions'])
    obstacles = set(tuple(obs) for obs in scenario['map']['obstacles'])
    agents = scenario['agents']
    
    dacbs = DACBS(dimensions, obstacles, agents, time_limit)
    solution = dacbs.solve()
    
    return solution