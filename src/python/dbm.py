"""
DBM (Dielectric Breakdown Model) implementation for Lichtenberg figure generation.

This module implements the Dielectric Breakdown Model, a physics-based simulation
that generates Lichtenberg-like fractal patterns by modeling the growth of
electrical discharge patterns through dielectric materials.

The algorithm simulates the stochastic process where electrical breakdown propagates
through a medium based on local electric field gradients, resulting in branching
fractal patterns similar to natural Lichtenberg figures.

Key features:
- Sparse matrix representation for efficient computation
- Probabilistic growth based on electric field strength
- Support for different growth parameters (eta, size, etc.)
- Visualization capabilities for generated patterns
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import scipy.ndimage as ndimage
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import spsolve
from tqdm import tqdm
from typing import Tuple, List


class DBM:
    def __init__(
        self,
        size: int = 101,
        eta: float = 1.0,
        outer_radius: float = 50.0,
        seed: int = 0,
    ):
        self.size = size
        self.eta = eta
        self.outer_radius = outer_radius
        self.center = size // 2

        np.random.seed(seed)

        self.grid = np.zeros((size, size), dtype=bool)
        self.grid[self.center, self.center] = True

        self.potential = np.zeros((size, size))
        self._initialize_potential()

        self.discharge_points = [(self.center, self.center)]

    def _initialize_potential(self):
        y, x = np.ogrid[: self.size, : self.size]
        dist_from_center = np.sqrt((x - self.center) ** 2 + (y - self.center) ** 2)

        mask = dist_from_center <= self.outer_radius

        self.potential[~mask] = 1.0
        self.potential[mask] = 0.0

    def _get_candidate_points(self) -> List[Tuple[int, int]]:
        candidates = set()

        for y, x in self.discharge_points:
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                ny, nx = y + dy, x + dx

                if 0 <= ny < self.size and 0 <= nx < self.size and not self.grid[ny, nx]:

                    dist = np.sqrt((nx - self.center) ** 2 + (ny - self.center) ** 2)
                    if dist <= self.outer_radius:
                        candidates.add((ny, nx))

        return list(candidates)

    def _solve_laplace_sparse(self, candidates: List[Tuple[int, int]]) -> np.ndarray:
        n = len(candidates)
        candidate_idx = {c: i for i, c in enumerate(candidates)}

        A = lil_matrix((n, n))
        b = np.zeros(n)

        y, x = np.ogrid[: self.size, : self.size]
        dist_from_center = np.sqrt((x - self.center) ** 2 + (y - self.center) ** 2)
        outer_boundary = dist_from_center >= self.outer_radius

        for i, (cy, cx) in enumerate(candidates):
            neighbors = []
            sum_fixed_potential = 0.0
            free_neighbors = 0

            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = cy + dy, cx + dx

                if 0 <= ny < self.size and 0 <= nx < self.size:
                    if self.grid[ny, nx]:
                        sum_fixed_potential += 0.0
                    elif outer_boundary[ny, nx]:
                        sum_fixed_potential += 1.0
                    else:
                        if (ny, nx) in candidate_idx:
                            free_neighbors += 1
                            j = candidate_idx[(ny, nx)]
                            A[i, j] = -1.0
                        else:
                            pass
                else:
                    pass

            A[i, i] = float(free_neighbors)
            b[i] = -sum_fixed_potential

        A_csc = A.tocsc()

        try:
            potentials = spsolve(A_csc, b)
        except:
            potentials = np.zeros(n)

        result = np.zeros((self.size, self.size))
        for i, (cy, cx) in enumerate(candidates):
            result[cy, cx] = potentials[i]

        return result

    def _solve_laplace_iterative(
        self, candidates: List[Tuple[int, int]], max_iter: int = 1000, tol: float = 1e-6
    ) -> np.ndarray:
        y, x = np.ogrid[: self.size, : self.size]
        dist_from_center = np.sqrt((x - self.center) ** 2 + (y - self.center) ** 2)
        outer_boundary = dist_from_center >= self.outer_radius
        interior = (dist_from_center < self.outer_radius) & (~self.grid)

        self.potential[self.grid] = 0.0
        self.potential[outer_boundary] = 1.0

        for _ in range(max_iter):
            old_potential = self.potential.copy()

            phi_up = old_potential[2:, 1:-1]
            phi_down = old_potential[:-2, 1:-1]
            phi_left = old_potential[1:-1, :-2]
            phi_right = old_potential[1:-1, 2:]

            phi_up_left = old_potential[2:, :-2]
            phi_up_right = old_potential[2:, 2:]
            phi_down_left = old_potential[:-2, :-2]
            phi_down_right = old_potential[:-2, 2:]

            new_potential = (
                phi_up + phi_down + phi_left + phi_right + phi_up_left + phi_up_right + phi_down_left + phi_down_right
            ) / 8.0

            self.potential[1:-1, 1:-1] = np.where(
                interior[1:-1, 1:-1],
                new_potential,
                old_potential[1:-1, 1:-1],
            )

            self.potential[self.grid] = 0.0
            self.potential[outer_boundary] = 1.0

            max_diff = np.max(np.abs(self.potential[interior] - old_potential[interior]))

            if max_diff < tol:
                break

        return self.potential

    def _calculate_growth_probabilities(self, candidates: List[Tuple[int, int]]) -> np.ndarray:
        potentials = np.array([self.potential[y, x] for (y, x) in candidates])

        probs = potentials**self.eta

        total = np.sum(probs)
        if total > 0:
            probs = probs / total

        return probs

    def grow(self, num_steps: int, method: str = "iterative") -> None:
        for step in tqdm(range(num_steps), desc="Growing discharge"):
            candidates = self._get_candidate_points()

            if not candidates:
                break

            if method == "sparse":
                candidate_potentials = self._solve_laplace_sparse(candidates)
                for (y, x), pot in zip(candidates, candidate_potentials):
                    self.potential[y, x] = pot
            else:
                self._solve_laplace_iterative(candidates)

            probs = self._calculate_growth_probabilities(candidates)

            if np.sum(probs) > 0:
                chosen_idx = np.random.choice(len(candidates), p=probs)
                new_point = candidates[chosen_idx]

                self.grid[new_point[0], new_point[1]] = True
                self.discharge_points.append(new_point)
            else:
                break

    def get_line_segments(self):
        segments = []

        point_dict = {}
        for y, x in self.discharge_points:
            point_dict[(y, x)] = len(point_dict)

        for y, x in self.discharge_points[1:]:
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                ny, nx = y + dy, x + dx

                if (ny, nx) in point_dict and point_dict[(ny, nx)] < point_dict[(y, x)]:
                    segments.append([(x, y), (nx, ny)])
                    break

        return segments

    def get_potential_field(self):
        return self.potential

    def visualize(self, figsize: int = 10, show_potential: bool = False):
        segments = self.get_line_segments()

        fig, ax = plt.subplots(figsize=(figsize, figsize))
        fig.patch.set_facecolor("black")

        if show_potential:
            potential = self.get_potential_field()
            y, x = np.ogrid[: self.size, : self.size]
            dist_from_center = np.sqrt((x - self.center) ** 2 + (y - self.center) ** 2)
            mask = dist_from_center <= self.outer_radius

            masked_potential = np.ma.masked_where(mask, potential)
            im = ax.imshow(
                masked_potential, cmap="plasma", origin="lower", extent=[0, self.size, 0, self.size], alpha=0.7
            )
            plt.colorbar(im, ax=ax, label="Electric Potential")

        ax.set_facecolor("black")

        if segments:
            lc = LineCollection(segments, colors="cyan", linewidths=1.0)
            ax.add_collection(lc)

        y, x = np.ogrid[: self.size, : self.size]
        dist_from_center = np.sqrt((x - self.center) ** 2 + (y - self.center) ** 2)
        circle = plt.Circle(
            (self.center, self.center), self.outer_radius, fill=False, color="white", linestyle="--", alpha=0.5
        )
        ax.add_patch(circle)

        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_aspect("equal")
        ax.axis("off")

        plt.tight_layout()
        return fig, ax


def main():
    eta = 1.0
    size = 101
    outer_radius = 45.0
    num_steps = 5000

    print(f"Dielectric Breakdown Model Simulation")
    print(f"η = {eta}, Grid size = {size}×{size}")
    print(f"Growing {num_steps} steps...")

    dbm = DBM(size=size, eta=eta, outer_radius=outer_radius, seed=42)
    dbm.grow(num_steps=num_steps, method="iterative")

    fig, ax = dbm.visualize(figsize=10, show_potential=False)
    plt.savefig("images/dmm1.png")

    fig2, ax2 = dbm.visualize(figsize=10, show_potential=True)
    plt.savefig("images/dmm2.png")


if __name__ == "__main__":
    main()
