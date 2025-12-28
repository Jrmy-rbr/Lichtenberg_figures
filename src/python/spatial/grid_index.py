import math
import numpy as np
from typing import List, Tuple, Set


class GridIndex:
    def __init__(self, cell_size: float = 0.1, bounds: Tuple[float, float, float, float] = (-1, -1, 1, 1)):
        """
        Initialize grid index for spatial line queries.
        
        Args:
            cell_size: Size of each grid cell
            bounds: (min_x, min_y, max_x, max_y) bounds of the space
        """
        self.cell_size = cell_size
        self.bounds = bounds
        self.grid = {}  # (x, y) -> List[LineIndex]
        self.lines = []  # Store actual line data
        self.grid_width = int(math.ceil((bounds[2] - bounds[0]) / cell_size))
        self.grid_height = int(math.ceil((bounds[3] - bounds[1]) / cell_size))
    
    def _point_to_cell(self, point: np.ndarray) -> Tuple[int, int]:
        """Convert point coordinates to grid cell indices."""
        x = int((point[0] - self.bounds[0]) / self.cell_size)
        y = int((point[1] - self.bounds[1]) / self.cell_size)
        
        # Clamp to grid bounds
        x = max(0, min(x, self.grid_width - 1))
        y = max(0, min(y, self.grid_height - 1))
        
        return (x, y)
    
    def _cell_distance(self, cell1: Tuple[int, int], cell2: Tuple[int, int]) -> float:
        """Calculate maximum distance between two cells."""
        # Chebyshev distance for grid cells
        return max(abs(cell1[0] - cell2[0]), abs(cell1[1] - cell2[1])) * self.cell_size
    
    def _line_intersects_grid_cells(self, start: np.ndarray, end: np.ndarray) -> Set[Tuple[int, int]]:
        """
        Get all grid cells that a line segment intersects.
        Uses Bresenham-like algorithm for line rasterization.
        """
        cells = set()
        start_cell = self._point_to_cell(start)
        end_cell = self._point_to_cell(end)
        
        # Simple approach: sample points along the line
        num_samples = max(abs(end_cell[0] - start_cell[0]), abs(end_cell[1] - start_cell[1])) + 1
        if num_samples <= 1:
            cells.add(start_cell)
            return cells
        
        for i in range(num_samples + 1):
            t = i / num_samples
            point = start + t * (end - start)
            cell = self._point_to_cell(point)
            cells.add(cell)
            
            # Also include neighboring cells to be safe
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    neighbor = (cell[0] + dx, cell[1] + dy)
                    if 0 <= neighbor[0] < self.grid_width and 0 <= neighbor[1] < self.grid_height:
                        cells.add(neighbor)
        
        return cells
    
    def add_line(self, line_idx: int, start: np.ndarray, end: np.ndarray):
        """Add a line segment to the grid index."""
        self.lines.append((start, end))
        cells = self._line_intersects_grid_cells(start, end)
        
        for cell in cells:
            if cell not in self.grid:
                self.grid[cell] = []
            self.grid[cell].append(line_idx)
    
    def query(self, point: np.ndarray, max_distance: float = 0.5) -> List[int]:
        """
        Find candidate line indices near a point using distance-based expansion.
        
        Args:
            point: Query point
            max_distance: Maximum search distance expansion
            
        Returns:
            List of candidate line indices
        """
        cell = self._point_to_cell(point)
        cells_to_check = {cell}
        checked_cells = set()
        candidates = []
        
        while cells_to_check:
            current_cell = cells_to_check.pop()
            if current_cell in checked_cells:
                continue
            checked_cells.add(current_cell)
            
            # Add lines from this cell
            if current_cell in self.grid:
                candidates.extend(self.grid[current_cell])
            
            # Stop if we have candidates or exceeded max distance
            if candidates or self._cell_distance(cell, current_cell) > max_distance:
                break
                
            # Add neighboring cells
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    neighbor = (current_cell[0] + dx, current_cell[1] + dy)
                    if (neighbor not in checked_cells and 
                        0 <= neighbor[0] < self.grid_width and 
                        0 <= neighbor[1] < self.grid_height):
                        cells_to_check.add(neighbor)
        
        # Remove duplicates
        return list(set(candidates))
    
    def get_line(self, line_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get the actual line data for a given index."""
        return self.lines[line_idx]
    
    def get_all_lines(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Get all lines in the index."""
        return self.lines
    
    def clear(self):
        """Clear the grid index."""
        self.grid.clear()
        self.lines.clear()


# Example usage and test
if __name__ == "__main__":
    # Create grid index
    grid = GridIndex(cell_size=0.1, bounds=(-1, -1, 1, 1))
    
    # Add some random lines
    np.random.seed(42)
    for i in range(100):
        start = np.random.uniform(-1, 1, 2)
        end = np.random.uniform(-1, 1, 2)
        grid.add_line(i, start, end)
    
    # Test query
    query_point = np.array([0.0, 0.0])
    candidates = grid.query(query_point, max_distance=0.3)
    
    print(f"Query point: {query_point}")
    print(f"Found {len(candidates)} candidate lines")
    print(f"Candidate indices: {candidates[:10]}")  # Show first 10
    
    # Test a point far from all lines
    far_point = np.array([0.9, 0.9])
    far_candidates = grid.query(far_point, max_distance=0.5)
    print(f"\nFar query point: {far_point}")
    print(f"Found {len(far_candidates)} candidate lines")