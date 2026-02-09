# pdcl/data/map_loader.py
"""
Map Loader - Load YAML maps

Simple wrapper để đọc map files
"""

import yaml
from pathlib import Path
from typing import Tuple, Set


class MapLoader:
    """
    Load map từ YAML file
    
    Map format:
```yaml
    map:
      dimensions: [rows, cols]
      obstacles:
        - [r1, c1]
        - [r2, c2]
        ...
```
    """
    
    def __init__(self, map_path: str):
        """
        Args:
            map_path: Path to YAML map file
        """
        self.map_path = Path(map_path)
        
        with open(map_path, 'r') as f:
            data = yaml.safe_load(f)
        
        self.dimensions = tuple(data['map']['dimensions'])
        self.obstacles = set(tuple(obs) for obs in data['map']['obstacles'])
        
        print(f"✅ Loaded map: {self.map_path.name}")
        print(f"   Dimensions: {self.dimensions}")
        print(f"   Obstacles: {len(self.obstacles)}")
    
    @property
    def rows(self) -> int:
        """Số rows"""
        return self.dimensions[0]
    
    @property
    def cols(self) -> int:
        """Số columns"""
        return self.dimensions[1]