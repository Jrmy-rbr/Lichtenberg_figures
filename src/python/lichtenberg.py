import math
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from itertools import count
import igraph as ig
from igraph import Vertex
from tqdm import tqdm
from spatial.rstar_tree import Point, RStarTree, SpatialObject, Rect

FRAME = (-1.1, 1.1, -1.1, 1.1)


class SpatialLine(SpatialObject):
    def __init__(self, line: tuple[np.ndarray, np.ndarray], id_: str) -> None:
        self.line = line
        self.id_ = id_

        xmin, ymin = min(line[0][0], line[1][0]), min(line[0][1], line[1][1])
        xmax, ymax = max(line[0][0], line[1][0]), max(line[0][1], line[1][1])
        self.bounding_box: Rect = (xmin, ymin, xmax, ymax)

    def dist_to_point(self, point: Point) -> float:
        return dists_to_lines(np.array(point), self.line)

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, SpatialLine):
            return False

        return self.id_ == value.id_ and (self.line[0] == value.line[0]).all() and (self.line[1] == value.line[1]).all()


class Tree:
    def __init__(self, root_pos) -> None:
        self.g = ig.Graph(directed=True)
        self.rstar_tree = RStarTree[SpatialLine](max_entries=8)
        self.g.add_vertex(pos=root_pos, children=[], parent=None)
        self.counter = count()

    def add_child(self, parent_vertex: Vertex, pos: np.ndarray):
        new_vertex = self.g.add_vertex(pos=pos, children=[], parent=parent_vertex)

        new_edge = self.g.add_edge(parent_vertex, new_vertex, name=str(next(self.counter)))

        parent_vertex["children"].append(new_vertex)
        spatial_line = SpatialLine((parent_vertex["pos"], new_vertex["pos"]), new_edge["name"])
        self.rstar_tree.insert(spatial_line.bounding_box, spatial_line)

    def insert_vertex_on_edge(self, vertex_pos, edge_idx):
        vs = self.vs
        current_source_vertex, current_target_vertex = (vs[self.es[edge_idx].source], vs[self.es[edge_idx].target])
        name_to_delete = self.g.es[edge_idx]["name"]

        spatial_line_to_delete = SpatialLine(
            (current_source_vertex["pos"], current_target_vertex["pos"]), name_to_delete
        )

        self.rstar_tree.delete(spatial_line_to_delete.bounding_box, spatial_line_to_delete)
        self.g.delete_edges(edge_idx)

        new_vertex = self.g.add_vertex(pos=vertex_pos, children=[current_target_vertex], parent=current_source_vertex)

        e_from_source = self.g.add_edge(current_source_vertex, new_vertex, name=str(next(self.counter)))
        e_to_target = self.g.add_edge(new_vertex, current_target_vertex, name=str(next(self.counter)))

        line_from_source = SpatialLine((current_source_vertex["pos"], new_vertex["pos"]), e_from_source["name"])
        self.rstar_tree.insert(line_from_source.bounding_box, line_from_source)
        line_to_target = SpatialLine((new_vertex["pos"], current_target_vertex["pos"]), e_to_target["name"])
        self.rstar_tree.insert(line_to_target.bounding_box, line_to_target)

        return new_vertex, e_from_source, e_to_target

    def get_descendant_number(self, vertex) -> int:
        if vertex["children"] == []:
            return 0

        return sum([1 + self.get_descendant_number(v) for v in vertex["children"]])

    def get_max_heigth(self, vertex) -> int:
        if vertex["children"] == []:
            return 0

        return max([1 + self.get_max_heigth(v) for v in vertex["children"]])

    @property
    def vs(self):
        return self.g.vs

    @property
    def es(self):
        return self.g.es


def euclidean_dist(a, b):
    return np.sqrt(((a - b) ** 2).sum())


def norm(v: np.ndarray) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1])


def dists_to_lines(pos: np.ndarray, lines: tuple[np.ndarray, np.ndarray]) -> float:
    source, target = lines[0], lines[1]
    v_pos = pos - source
    v_target = target - source
    v_target_norm = norm(v_target)
    v_target_normalized = v_target / v_target_norm
    lambdas = v_target_normalized[0] * v_pos[0] + v_target_normalized[1] * v_pos[1]
    lambdas_clip = min(max(lambdas, 0), v_target_norm)

    return float(norm(pos - (source + v_target_normalized * lambdas_clip)))


def get_closest_line_idx_and_pos(pos: np.ndarray, tree: Tree) -> tuple[int, float, np.ndarray]:
    _, closest_line = tree.rstar_tree.knearest((pos[0], pos[1]), k=1)[0]
    # print(f"nearest line id: {closest_line.id_}")
    closest_edge = tree.es.find(name=closest_line.id_)

    source, target = closest_line.line
    v_pos = pos - source
    v_target = target - source
    v_target_norm = norm(v_target)
    v_target_normalized = v_target / v_target_norm
    lambdas = sum(v_target_normalized * v_pos)
    lambdas_clip = min(max(lambdas, 0), v_target_norm)

    return (closest_edge.index, float(lambdas_clip), (source + v_target_normalized * lambdas_clip))


def get_rnd_pos():
    pos = np.random.random(2)
    return pos * 2.0 - 1.0


def make_tree(
    start_pos: np.ndarray,
    max_step_size: float,
    seed: int,
    maxit: int,
) -> Tree:
    t = Tree(root_pos=start_pos)
    np.random.seed(seed)

    frac = 0.3
    min_coef, mid_coef, max_coef = 0.8, 0.6, 0.6
    coef = np.concatenate(
        [
            np.linspace(min_coef, mid_coef, int(frac * maxit)),
            np.linspace(mid_coef, max_coef, int((1 - frac) * maxit + 5)),
        ]
    )
    for i in tqdm(range(maxit)):

        new_rdn_pos = get_rnd_pos()
        if norm(new_rdn_pos) > 1:
            continue

        vs = t.vs
        if len(t.es) > 0:
            closest_line_idx, lambda_, closest_pos = get_closest_line_idx_and_pos(new_rdn_pos, t)
            closest_edge = t.es[closest_line_idx]
            source_pos, target_pos = vs[closest_edge.source]["pos"], vs[closest_edge.target]["pos"]
            closest_edge_length = euclidean_dist(source_pos, target_pos)
            vec_source_target = target_pos - source_pos
            smallest_dist_to_tree = float(norm(new_rdn_pos - closest_pos))

            updated_lambda = max(0.0, (lambda_ - smallest_dist_to_tree))
            if lambda_ >= closest_edge_length - 1e-6:
                conn_vertex = vs[closest_edge.target]
            elif updated_lambda == 0.0:
                conn_vertex = vs[closest_edge.source]
            else:
                connection_vertex_pos = source_pos + updated_lambda * vec_source_target
                conn_vertex, _, _ = t.insert_vertex_on_edge(connection_vertex_pos, closest_edge.index)
        else:
            conn_vertex = vs[0]

        conn_pos = conn_vertex["pos"]
        if len(t.es) > 0:
            p = coef[i]
            vec_to_new_rnd_pos = new_rdn_pos - conn_pos
            vec_to_new_rnd_pos /= norm(vec_to_new_rnd_pos)
            bias_vector = vec_source_target / norm(vec_source_target)
            new_target_pos = conn_pos + (p * bias_vector + (1 - p) * vec_to_new_rnd_pos)
        else:
            new_target_pos = new_rdn_pos

        con_pos_to_rnd_new_target_pos_vec = new_target_pos - conn_pos
        con_pos_to_rnd_new_target_pos_dist = float(norm(con_pos_to_rnd_new_target_pos_vec))
        con_pos_to_rnd_new_target_pos_vec /= con_pos_to_rnd_new_target_pos_dist

        con_pos_to_new_rnd_pos_dist = norm(new_rdn_pos - conn_pos)
        step_size = min(con_pos_to_new_rnd_pos_dist, max_step_size)
        new_pos = conn_pos + con_pos_to_rnd_new_target_pos_vec * step_size

        t.add_child(conn_vertex, pos=new_pos)

    return t


if __name__ == "__main__":
    step_size = 0.05
    maxit = 10_000
    normalization_factor = 5

    t = make_tree(np.array([0.0, -1.0]), step_size, seed=0, maxit=maxit)

    segs = [[t.vs[e.source]["pos"], t.vs[e.target]["pos"]] for e in t.es]
    lwidths = [0.3 + (t.get_max_heigth(t.vs[e.target])) ** 0.8 / normalization_factor for e in t.es]
    lc = LineCollection(segs, linewidths=lwidths, color="tab:cyan")

    plt.figure(figsize=(8, 8))

    ax = plt.axes()
    ax.set_facecolor("black")
    ax.add_collection(lc)
    ax.spines["left"].set_visible(False)

    plt.tick_params(
        axis="both",  # changes apply to both the x-axis and the y-axis
        which="both",  # both major and minor ticks are affected
        bottom=False,  # ticks along the bottom edge are off
        top=False,  # ticks along the top edge are off
        left=False,
        right=False,
        labelleft=False,
        labelbottom=False,  # labels along the bottom edge are off
    )
    plt.tight_layout()
    plt.axis(FRAME)
    plt.show()
