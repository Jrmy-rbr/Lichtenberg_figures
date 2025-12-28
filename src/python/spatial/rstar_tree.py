from abc import ABC, abstractmethod
import math
import heapq
from typing import List, Tuple, Optional, Generic, TypeVar

Rect = Tuple[float, float, float, float]
Point = Tuple[float, float]


# -------------------- Geometry helpers --------------------
def area(rect: Rect) -> float:
    return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])


def perimeter(rect: Rect) -> float:
    return 2.0 * ((rect[2] - rect[0]) + (rect[3] - rect[1]))


def overlap_area(r1: Rect, r2: Rect) -> float:
    xmin = max(r1[0], r2[0])
    ymin = max(r1[1], r2[1])
    xmax = min(r1[2], r2[2])
    ymax = min(r1[3], r2[3])
    if xmax <= xmin or ymax <= ymin:
        return 0.0
    return (xmax - xmin) * (ymax - ymin)


def enlarge(r1: Rect, r2: Rect) -> Rect:
    return (
        min(r1[0], r2[0]),
        min(r1[1], r2[1]),
        max(r1[2], r2[2]),
        max(r1[3], r2[3]),
    )


def point_rect_mindist(p: Point, r: Rect) -> float:
    x, y = p
    dx = 0.0
    if x < r[0]:
        dx = r[0] - x
    elif x > r[2]:
        dx = x - r[2]
    dy = 0.0
    if y < r[1]:
        dy = r[1] - y
    elif y > r[3]:
        dy = y - r[3]
    return dx * dx + dy * dy


# ---------------------Objects------------------


class SpatialObject(ABC):

    @abstractmethod
    def dist_to_point(self, point: Point) -> float:
        raise NotImplementedError()


# -------------------- Node --------------------
class RStarNode:
    def __init__(self, is_leaf: bool = True):
        self.is_leaf = is_leaf
        self.children: List["RStarNode"] = []
        self.entries: List[Tuple[Rect, SpatialObject]] = []
        self.mbr: Optional[Rect] = None
        self.parent: Optional["RStarNode"] = None

    def update_mbr(self):
        if self.is_leaf:
            rects = [r for (r, _) in self.entries]
        else:
            rects = [c.mbr for c in self.children if c.mbr is not None]
        if not rects:
            self.mbr = None
            return
        xmin = min(r[0] for r in rects)
        ymin = min(r[1] for r in rects)
        xmax = max(r[2] for r in rects)
        ymax = max(r[3] for r in rects)
        self.mbr = (xmin, ymin, xmax, ymax)


# -------------------- R*-Tree --------------------
T = TypeVar("T", bound=SpatialObject)

ItemType = list[tuple[Rect, SpatialObject]] | list[tuple[Rect | None, RStarNode]]


class RStarTree(Generic[T]):
    def __init__(self, max_entries: int = 8, min_entries: Optional[int] = None):
        assert max_entries >= 4, "max_entries should be at least 4"
        self.max_entries = max_entries
        self.min_entries = min_entries or max_entries // 2
        self.root = RStarNode(is_leaf=True)

    # -------- Insertion --------
    def insert(self, rect: Rect, obj: T):
        self._insert(self.root, rect, obj)
        if self._is_overfull(self.root):
            self._split_root()

    def _is_overfull(self, node: RStarNode) -> bool:
        return (node.is_leaf and len(node.entries) > self.max_entries) or (
            (not node.is_leaf) and len(node.children) > self.max_entries
        )

    def _insert(self, node: RStarNode, rect: Rect, obj: T):
        if node.is_leaf:
            node.entries.append((rect, obj))
        else:
            # Choose subtree: minimal area enlargement, then area, then perimeter
            def key_fn(c: RStarNode):
                before = area(c.mbr)
                after = area(enlarge(c.mbr, rect))
                return (after - before, before, perimeter(c.mbr))

            best_child = min(node.children, key=key_fn)
            self._insert(best_child, rect, obj)
            best_child.update_mbr()

        node.update_mbr()

        if self._is_overfull(node):
            left, right = self._split_node(node)
            if node.parent is None:
                # Promote to new root
                new_root = RStarNode(is_leaf=False)
                new_root.children = [left, right]
                left.parent = new_root
                right.parent = new_root
                new_root.update_mbr()
                self.root = new_root
            else:
                parent = node.parent
                # Replace node with left+right
                parent.children.remove(node)
                parent.children.extend([left, right])
                left.parent = parent
                right.parent = parent
                parent.update_mbr()

    def _split_root(self):
        left, right = self._split_node(self.root)
        new_root = RStarNode(is_leaf=False)
        new_root.children = [left, right]
        left.parent = new_root
        right.parent = new_root
        new_root.update_mbr()
        self.root = new_root

    # -------- Proper R*-Split (ChooseSplitAxis + ChooseSplitIndex) --------
    def _split_node(self, node: RStarNode) -> Tuple[RStarNode, RStarNode]:
        if node.is_leaf:
            items: ItemType = node.entries  # list[(rect, obj)]
        else:
            items = [(c.mbr, c) for c in node.children]  # list[(rect, child)]

        get_rect = lambda e: e[0]

        N = len(items)
        m = self.min_entries
        M = N  # current count (overflowed by 1 typically)

        # --- ChooseSplitAxis ---
        best_sorted: List = []
        best_margin_sum = float("inf")

        for axis in (0, 1):  # 0=x, 1=y
            for sort_upper in (False, True):
                key_index = axis + (2 if sort_upper else 0)
                cand = sorted(items, key=lambda e: get_rect(e)[key_index])
                # evaluate margin sums across all distribution indices
                margin_sum = 0.0
                for k in range(m, M - m + 1):
                    L = [get_rect(e) for e in cand[:k]]
                    R = [get_rect(e) for e in cand[k:]]
                    l_mbr = (
                        min(r[0] for r in L),
                        min(r[1] for r in L),
                        max(r[2] for r in L),
                        max(r[3] for r in L),
                    )
                    r_mbr = (
                        min(r[0] for r in R),
                        min(r[1] for r in R),
                        max(r[2] for r in R),
                        max(r[3] for r in R),
                    )
                    margin_sum += perimeter(l_mbr) + perimeter(r_mbr)
                if margin_sum < best_margin_sum:
                    best_margin_sum = margin_sum
                    best_sorted = cand

        # --- ChooseSplitIndex ---
        best_k = None
        best_overlap = float("inf")
        best_area_sum = float("inf")
        for k in range(m, M - m + 1):
            L = [get_rect(e) for e in best_sorted[:k]]
            R = [get_rect(e) for e in best_sorted[k:]]
            l_mbr = (
                min(r[0] for r in L),
                min(r[1] for r in L),
                max(r[2] for r in L),
                max(r[3] for r in L),
            )
            r_mbr = (
                min(r[0] for r in R),
                min(r[1] for r in R),
                max(r[2] for r in R),
                max(r[3] for r in R),
            )
            ov = overlap_area(l_mbr, r_mbr)
            a_sum = area(l_mbr) + area(r_mbr)
            if ov < best_overlap or (ov == best_overlap and a_sum < best_area_sum):
                best_overlap = ov
                best_area_sum = a_sum
                best_k = k

        left_items = best_sorted[:best_k]
        right_items = best_sorted[best_k:]

        if node.is_leaf:
            left = RStarNode(is_leaf=True)
            right = RStarNode(is_leaf=True)
            left.entries = left_items
            right.entries = right_items
        else:
            left = RStarNode(is_leaf=False)
            right = RStarNode(is_leaf=False)
            left.children = [e[1] for e in left_items]
            right.children = [e[1] for e in right_items]
            for c in left.children:
                c.parent = left
            for c in right.children:
                c.parent = right

        left.update_mbr()
        right.update_mbr()
        return left, right

    # -------- Search --------
    def search(self, rect: Rect) -> List[T]:
        out: List[T] = []
        self._search(self.root, rect, out)
        return out

    def _search(self, node: RStarNode, rect: Rect, out: List[T]):
        if node.mbr is None:
            return
        if node.is_leaf:
            for r, obj in node.entries:
                if overlap_area(r, rect) > 0.0:
                    out.append(obj)
        else:
            for c in node.children:
                if c.mbr and overlap_area(c.mbr, rect) > 0.0:
                    self._search(c, rect, out)

    # -------- Delete + Condense-Tree --------
    def delete(self, rect: Rect, obj: T) -> bool:
        return self._delete(self.root, rect, obj)

    def _delete(self, node: RStarNode, rect: Rect, obj: T) -> bool:
        if node.is_leaf:
            for i, (r, o) in enumerate(node.entries):
                if r == rect and o == obj:
                    node.entries.pop(i)
                    node.update_mbr()
                    self._condense_tree(node)
                    # shrink root if needed
                    if not self.root.is_leaf and len(self.root.children) == 1:
                        self.root = self.root.children[0]
                        self.root.parent = None
                    return True
            return False
        else:
            for child in list(node.children):
                if child.mbr and overlap_area(child.mbr, rect) > 0.0:
                    if self._delete(child, rect, obj):
                        node.update_mbr()
                        return True
            return False

    def _condense_tree(self, node: RStarNode):
        # Collect orphaned entries for reinsertion
        reinsert: List[Tuple[Rect, T]] = []
        while node is not self.root:
            parent = node.parent
            if node.is_leaf:
                if len(node.entries) < self.min_entries:
                    if parent:
                        parent.children.remove(node)
                        reinsert.extend(node.entries)
                else:
                    node.update_mbr()
            else:
                if len(node.children) < self.min_entries:
                    if parent:
                        parent.children.remove(node)
                        # flatten subtree into entries
                        stack = [node]
                        while stack:
                            n = stack.pop()
                            if n.is_leaf:
                                reinsert.extend(n.entries)
                            else:
                                stack.extend(n.children)
                else:
                    node.update_mbr()
            node = parent if parent else self.root
        node.update_mbr()  # root
        for r, o in reinsert:
            self.insert(r, o)

    # -------- k-Nearest Neighbors (best-first) --------
    def knearest(self, point: Point, k: int = 1, max_distance: Optional[float] = None) -> List[Tuple[float, T]]:
        if self.root.mbr is None:
            return []
        heap: List[Tuple[float, int, RStarNode | tuple[Rect, T]]] = []
        counter = 0

        def push_node(n: RStarNode):
            nonlocal counter
            if n.mbr is None:
                return
            heapq.heappush(heap, (point_rect_mindist(point, n.mbr), counter, n))
            counter += 1

        push_node(self.root)
        results: list[tuple[float, object]] = []
        best_sq = math.inf if max_distance is None else max_distance * max_distance

        while heap and (len(results) < k or heap[0][0] <= best_sq):
            sqd, _, item = heapq.heappop(heap)
            if sqd > best_sq:
                break
            if isinstance(item, RStarNode):
                n = item
                if n.is_leaf:
                    for r, obj in n.entries:
                        d = obj.dist_to_point(point)
                        if d <= best_sq:
                            heapq.heappush(heap, (d, counter, (r, obj)))
                            counter += 1
                else:
                    for c in n.children:
                        push_node(c)
            else:
                r, obj = item
                dist = math.sqrt(sqd)
                results.append((dist, obj))
                if len(results) == k:
                    best_sq = sqd
        results.sort(key=lambda t: t[0])
        return results[:k]


# Example usage
if __name__ == "__main__":
    from scipy.spatial import KDTree
    from timeit import timeit
    import numpy as np

    class StringSpatialObject(SpatialObject):
        def __init__(self, val: str, r: Rect) -> None:
            self.val = val
            self.r = r
            super().__init__()

        def dist_to_point(self, point: Point) -> float:
            return point_rect_mindist(point, self.r)

    rstar = RStarTree(max_entries=4)
    np.random.seed(0)
    poses = np.random.random((30_000, 2))
    # data = [((i, j, i, j), f"obj{i}") for i, j in product(range(100), range(100))]
    for i, pos in enumerate(poses):
        r = (pos[0], pos[1], pos[0], pos[1])
        rstar.insert(r, StringSpatialObject(f"obj{i}", r))

    kd_tree = KDTree(poses)
    # print("Range search (2,2)-(5,5):", rstar.search((2, 2, 5, 5)))

    # print("Deleting obj3...")
    # rstar.delete((3, 3, 4, 4), "obj3")
    # print("All after deletion:", rstar.search((0, 0, 10, 10)))

    # k-NN examples
    p = (0.1, 0.15)
    N = 5
    # print("1-NN to", p, ":", rstar.knearest(p, k=1))
    # print("3-NN to", p, ":", rstar.knearest(p, k=3))

    t_rstar = timeit(lambda: rstar.knearest(p, k=1), number=N)
    t_kd = timeit(lambda: kd_tree.query(p, k=1), number=N)

    # print("1-NN to", p, ":", kd_tree.query(p, k=1)[0])
    # print("3-NN to", p, ":", kd_tree.query(p, k=3)[0])

    print(f"{t_rstar/N=}")
    print(f"{t_kd/N=}")
