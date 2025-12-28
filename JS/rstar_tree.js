// Port of src/python/spatial/rstar_tree.py to JavaScript for browser usage.

function area(rect) {
  return Math.max(0, rect[2] - rect[0]) * Math.max(0, rect[3] - rect[1]);
}

function perimeter(rect) {
  return 2 * ((rect[2] - rect[0]) + (rect[3] - rect[1]));
}

function overlapArea(r1, r2) {
  const xmin = Math.max(r1[0], r2[0]);
  const ymin = Math.max(r1[1], r2[1]);
  const xmax = Math.min(r1[2], r2[2]);
  const ymax = Math.min(r1[3], r2[3]);
  if (xmax <= xmin || ymax <= ymin) {
    return 0;
  }
  return (xmax - xmin) * (ymax - ymin);
}

function enlarge(r1, r2) {
  return [
    Math.min(r1[0], r2[0]),
    Math.min(r1[1], r2[1]),
    Math.max(r1[2], r2[2]),
    Math.max(r1[3], r2[3]),
  ];
}

function pointRectMinDist(p, r) {
  const [x, y] = p;
  let dx = 0;
  if (x < r[0]) {
    dx = r[0] - x;
  } else if (x > r[2]) {
    dx = x - r[2];
  }

  let dy = 0;
  if (y < r[1]) {
    dy = r[1] - y;
  } else if (y > r[3]) {
    dy = y - r[3];
  }

  return dx * dx + dy * dy;
}

class SpatialObject {
  // Implement distToPoint(point: [number, number]) in subclasses.
  distToPoint(_point) {
    throw new Error("distToPoint not implemented");
  }
}

class RStarNode {
  constructor(isLeaf = true) {
    this.isLeaf = isLeaf;
    this.children = [];
    this.entries = [];
    this.mbr = null;
    this.parent = null;
  }

  updateMBR() {
    const rects = this.isLeaf
      ? this.entries.map(([r]) => r)
      : this.children.filter((c) => c.mbr).map((c) => c.mbr);

    if (!rects.length) {
      this.mbr = null;
      return;
    }

    const xmin = Math.min(...rects.map((r) => r[0]));
    const ymin = Math.min(...rects.map((r) => r[1]));
    const xmax = Math.max(...rects.map((r) => r[2]));
    const ymax = Math.max(...rects.map((r) => r[3]));
    this.mbr = [xmin, ymin, xmax, ymax];
  }
}

class MinHeap {
  constructor() {
    this.data = [];
  }

  push(item) {
    this.data.push(item);
    this.#siftUp(this.data.length - 1);
  }

  pop() {
    if (!this.data.length) {
      return undefined;
    }
    const top = this.data[0];
    const last = this.data.pop();
    if (this.data.length && last !== undefined) {
      this.data[0] = last;
      this.#siftDown(0);
    }
    return top;
  }

  peek() {
    return this.data[0];
  }

  get length() {
    return this.data.length;
  }

  #siftUp(idx) {
    while (idx > 0) {
      const parent = Math.floor((idx - 1) / 2);
      if (this.data[parent][0] <= this.data[idx][0]) {
        break;
      }
      [this.data[parent], this.data[idx]] = [this.data[idx], this.data[parent]];
      idx = parent;
    }
  }

  #siftDown(idx) {
    const n = this.data.length;
    while (true) {
      const left = idx * 2 + 1;
      const right = idx * 2 + 2;
      let smallest = idx;

      if (left < n && this.data[left][0] < this.data[smallest][0]) {
        smallest = left;
      }
      if (right < n && this.data[right][0] < this.data[smallest][0]) {
        smallest = right;
      }
      if (smallest === idx) {
        break;
      }
      [this.data[idx], this.data[smallest]] = [this.data[smallest], this.data[idx]];
      idx = smallest;
    }
  }
}

class RStarTree {
  constructor(maxEntries = 8, minEntries = null) {
    if (maxEntries < 4) {
      throw new Error("maxEntries should be at least 4");
    }
    this.maxEntries = maxEntries;
    this.minEntries = minEntries || Math.floor(maxEntries / 2);
    this.root = new RStarNode(true);
  }

  insert(rect, obj) {
    this.#insert(this.root, rect, obj);
    if (this.#isOverfull(this.root)) {
      this.#splitRoot();
    }
  }

  search(rect) {
    const out = [];
    this.#search(this.root, rect, out);
    return out;
  }

  delete(rect, obj) {
    return this.#delete(this.root, rect, obj);
  }

  knearest(point, k = 1, maxDistance = null) {
    if (!this.root.mbr) {
      return [];
    }

    const heap = new MinHeap();
    let counter = 0;

    const pushNode = (node) => {
      if (!node.mbr) {
        return;
      }
      heap.push([pointRectMinDist(point, node.mbr), counter++, node]);
    };

    pushNode(this.root);
    const results = [];
    let bestSq = maxDistance == null ? Number.POSITIVE_INFINITY : maxDistance * maxDistance;

    while (heap.length && (results.length < k || heap.peek()[0] <= bestSq)) {
      const [sqd, , item] = heap.pop();
      if (sqd > bestSq) {
        break;
      }

      if (item instanceof RStarNode) {
        const n = item;
        if (n.isLeaf) {
          for (const [r, obj] of n.entries) {
            const d = obj.distToPoint(point);
            if (d <= bestSq) {
              heap.push([d, counter++, [r, obj]]);
            }
          }
        } else {
          for (const child of n.children) {
            pushNode(child);
          }
        }
      } else {
        const [r, obj] = item;
        const dist = Math.sqrt(sqd);
        results.push([dist, obj]);
        if (results.length === k) {
          bestSq = sqd;
        }
      }
    }

    results.sort((a, b) => a[0] - b[0]);
    return results.slice(0, k);
  }

  #search(node, rect, out) {
    if (!node.mbr) {
      return;
    }
    if (node.isLeaf) {
      for (const [r, obj] of node.entries) {
        if (overlapArea(r, rect) > 0) {
          out.push(obj);
        }
      }
    } else {
      for (const child of node.children) {
        if (child.mbr && overlapArea(child.mbr, rect) > 0) {
          this.#search(child, rect, out);
        }
      }
    }
  }

  #delete(node, rect, obj) {
    if (node.isLeaf) {
      for (let i = 0; i < node.entries.length; i += 1) {
        const [r, o] = node.entries[i];
        const rectMatches =
          r === rect ||
          (Array.isArray(r) &&
            Array.isArray(rect) &&
            r.length === rect.length &&
            r.every((v, idx) => v === rect[idx]));
        const objMatches =
          o === obj || (typeof o.equals === "function" && o.equals(obj));
        if (rectMatches && objMatches) {
          node.entries.splice(i, 1);
          node.updateMBR();
          this.#condenseTree(node);
          if (!this.root.isLeaf && this.root.children.length === 1) {
            this.root = this.root.children[0];
            this.root.parent = null;
          }
          return true;
        }
      }
      return false;
    }

    for (const child of [...node.children]) {
      if (child.mbr && overlapArea(child.mbr, rect) > 0) {
        if (this.#delete(child, rect, obj)) {
          node.updateMBR();
          return true;
        }
      }
    }
    return false;
  }

  #condenseTree(node) {
    const reinsert = [];
    while (node !== this.root) {
      const parent = node.parent;
      if (node.isLeaf) {
        if (node.entries.length < this.minEntries) {
          if (parent) {
            parent.children = parent.children.filter((c) => c !== node);
            reinsert.push(...node.entries);
          }
        } else {
          node.updateMBR();
        }
      } else if (node.children.length < this.minEntries) {
        if (parent) {
          parent.children = parent.children.filter((c) => c !== node);
          const stack = [node];
          while (stack.length) {
            const n = stack.pop();
            if (n.isLeaf) {
              reinsert.push(...n.entries);
            } else {
              stack.push(...n.children);
            }
          }
        }
      } else {
        node.updateMBR();
      }

      node = parent || this.root;
    }
    node.updateMBR();
    for (const entry of reinsert) {
      const [r, o] = entry;
      this.insert(r, o);
    }
  }

  #isOverfull(node) {
    return (node.isLeaf && node.entries.length > this.maxEntries) || (!node.isLeaf && node.children.length > this.maxEntries);
  }

  #insert(node, rect, obj) {
    if (node.isLeaf) {
      node.entries.push([rect, obj]);
    } else {
      const keyFn = (c) => {
        const before = area(c.mbr);
        const after = area(enlarge(c.mbr, rect));
        return [after - before, before, perimeter(c.mbr)];
      };
      const bestChild = [...node.children].sort((a, b) => {
        const ka = keyFn(a);
        const kb = keyFn(b);
        return ka[0] - kb[0] || ka[1] - kb[1] || ka[2] - kb[2];
      })[0];
      this.#insert(bestChild, rect, obj);
      bestChild.updateMBR();
    }

    node.updateMBR();

    if (this.#isOverfull(node)) {
      const [left, right] = this.#splitNode(node);
      if (!node.parent) {
        const newRoot = new RStarNode(false);
        newRoot.children = [left, right];
        left.parent = newRoot;
        right.parent = newRoot;
        newRoot.updateMBR();
        this.root = newRoot;
      } else {
        const parent = node.parent;
        parent.children = parent.children.filter((c) => c !== node);
        parent.children.push(left, right);
        left.parent = parent;
        right.parent = parent;
        parent.updateMBR();
      }
    }
  }

  #splitRoot() {
    const [left, right] = this.#splitNode(this.root);
    const newRoot = new RStarNode(false);
    newRoot.children = [left, right];
    left.parent = newRoot;
    right.parent = newRoot;
    newRoot.updateMBR();
    this.root = newRoot;
  }

  #splitNode(node) {
    const items = node.isLeaf ? node.entries : node.children.map((c) => [c.mbr, c]);
    const getRect = (entry) => entry[0];

    const N = items.length;
    const m = this.minEntries;
    const M = N;

    let bestSorted = [];
    let bestMarginSum = Number.POSITIVE_INFINITY;

    for (const axis of [0, 1]) {
      for (const sortUpper of [false, true]) {
        const keyIndex = axis + (sortUpper ? 2 : 0);
        const cand = [...items].sort((a, b) => getRect(a)[keyIndex] - getRect(b)[keyIndex]);
        let marginSum = 0;
        for (let k = m; k <= M - m; k += 1) {
          const L = cand.slice(0, k).map(getRect);
          const R = cand.slice(k).map(getRect);
          const lMBR = [
            Math.min(...L.map((r) => r[0])),
            Math.min(...L.map((r) => r[1])),
            Math.max(...L.map((r) => r[2])),
            Math.max(...L.map((r) => r[3])),
          ];
          const rMBR = [
            Math.min(...R.map((r) => r[0])),
            Math.min(...R.map((r) => r[1])),
            Math.max(...R.map((r) => r[2])),
            Math.max(...R.map((r) => r[3])),
          ];
          marginSum += perimeter(lMBR) + perimeter(rMBR);
        }
        if (marginSum < bestMarginSum) {
          bestMarginSum = marginSum;
          bestSorted = cand;
        }
      }
    }

    let bestK = null;
    let bestOverlap = Number.POSITIVE_INFINITY;
    let bestAreaSum = Number.POSITIVE_INFINITY;
    for (let k = m; k <= M - m; k += 1) {
      const L = bestSorted.slice(0, k).map(getRect);
      const R = bestSorted.slice(k).map(getRect);
      const lMBR = [
        Math.min(...L.map((r) => r[0])),
        Math.min(...L.map((r) => r[1])),
        Math.max(...L.map((r) => r[2])),
        Math.max(...L.map((r) => r[3])),
      ];
      const rMBR = [
        Math.min(...R.map((r) => r[0])),
        Math.min(...R.map((r) => r[1])),
        Math.max(...R.map((r) => r[2])),
        Math.max(...R.map((r) => r[3])),
      ];
      const ov = overlapArea(lMBR, rMBR);
      const aSum = area(lMBR) + area(rMBR);
      if (ov < bestOverlap || (ov === bestOverlap && aSum < bestAreaSum)) {
        bestOverlap = ov;
        bestAreaSum = aSum;
        bestK = k;
      }
    }

    const leftItems = bestSorted.slice(0, bestK);
    const rightItems = bestSorted.slice(bestK);

    let left;
    let right;

    if (node.isLeaf) {
      left = new RStarNode(true);
      right = new RStarNode(true);
      left.entries = leftItems;
      right.entries = rightItems;
    } else {
      left = new RStarNode(false);
      right = new RStarNode(false);
      left.children = leftItems.map((e) => e[1]);
      right.children = rightItems.map((e) => e[1]);
      for (const c of left.children) {
        c.parent = left;
      }
      for (const c of right.children) {
        c.parent = right;
      }
    }

    left.updateMBR();
    right.updateMBR();
    return [left, right];
  }
}

if (typeof window !== "undefined") {
  window.RStarTree = RStarTree;
  window.SpatialObject = SpatialObject;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { RStarTree, SpatialObject, RStarNode };
}
