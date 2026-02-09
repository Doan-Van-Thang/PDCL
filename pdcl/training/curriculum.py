# pdcl/training/curriculum.py
"""
Curriculum Learning cho PDCL

Theo Algorithm 3 và Figure 8:
- Train trên 3 maps: easy → medium → hard
- Mỗi map có obstacle density khác nhau
"""

from typing import List, Tuple
import numpy as np


class CurriculumScheduler:
    """
    Curriculum Learning Scheduler
    
    Paper Algorithm 3:
    - Train theo thứ tự: warehouse-14-14-2-2-2 → 2-2-1 → 3-2-1
    - Mỗi map được train một phần của total steps
    """
    
    def __init__(self, 
                 maps: List[str],
                 total_steps: int = 300000):
        """
        Args:
            maps: List map names (easy → hard)
            total_steps: Total training steps (Table 11: N_ts = 300,000)
        """
        self.maps = maps
        self.total_steps = total_steps
        self.num_maps = len(maps)
        
        # Chia đều steps cho mỗi map
        self.steps_per_map = total_steps // self.num_maps
        
        # Track current map
        self.current_map_idx = 0
        self.steps_in_current_map = 0
    
    def get_current_map(self) -> str:
        """Lấy map hiện tại"""
        return self.maps[self.current_map_idx]
    
    def step(self):
        """
        Update curriculum sau mỗi step
        
        Chuyển sang map tiếp theo nếu đã đủ steps
        """
        self.steps_in_current_map += 1
        
        # Check nếu cần chuyển map
        if (self.steps_in_current_map >= self.steps_per_map and 
            self.current_map_idx < self.num_maps - 1):
            
            self.current_map_idx += 1
            self.steps_in_current_map = 0
            
            print(f"\n{'='*60}")
            print(f"📚 CURRICULUM: Chuyển sang map {self.current_map_idx + 1}/{self.num_maps}")
            print(f"   Map: {self.maps[self.current_map_idx]}")
            print(f"{'='*60}\n")
    
    def get_progress(self) -> Tuple[int, int, float]:
        """
        Lấy training progress
        
        Returns:
            current_map_idx: Index của map hiện tại
            steps_in_map: Steps trong map hiện tại
            overall_progress: Overall progress (0-1)
        """
        total_steps_so_far = (
            self.current_map_idx * self.steps_per_map + 
            self.steps_in_current_map
        )
        overall_progress = total_steps_so_far / self.total_steps
        
        return self.current_map_idx, self.steps_in_current_map, overall_progress