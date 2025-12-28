// Port of src/python/lichtenberg.py to browser-friendly JavaScript.
// Requires rstar_tree.js to be loaded first so RStarTree/SpatialObject are available.

const inBrowser = typeof window !== "undefined";
const { RStarTree: RStarTreeClass, SpatialObject: SpatialObjectClass } = (() => {
  if (inBrowser && window.RStarTree) {
    return { RStarTree: window.RStarTree, SpatialObject: window.SpatialObject };
  }
  if (typeof module !== "undefined" && module.exports) {
    return require("./rstar_tree.js");
  }
  throw new Error("RStarTree/SpatialObject not available");
})();

const FRAME = [-1.1, 1.1, -1.1, 1.1];

class SpatialLine extends SpatialObjectClass {
  constructor(line, id) {
    super();
    this.line = line; // [sourceVec, targetVec]
    this.id = id;

    const [[x1, y1], [x2, y2]] = line;
    const xmin = Math.min(x1, x2);
    const ymin = Math.min(y1, y2);
    const xmax = Math.max(x1, x2);
    const ymax = Math.max(y1, y2);
    this.boundingBox = [xmin, ymin, xmax, ymax];
  }

  distToPoint(point) {
    return distsToLines(point, this.line);
  }

  equals(other) {
    if (!(other instanceof SpatialLine)) return false;
    return (
      this.id === other.id &&
      this.line[0][0] === other.line[0][0] &&
      this.line[0][1] === other.line[0][1] &&
      this.line[1][0] === other.line[1][0] &&
      this.line[1][1] === other.line[1][1]
    );
  }
}

class Tree {
  constructor(rootPos) {
    this.vertices = [];
    this.edges = [];
    this.rstarTree = new RStarTreeClass(8);
    this.counter = 0;

    const root = { pos: rootPos.slice(), children: [], parent: null };
    this.vertices.push(root);
  }

  addChild(parentVertex, pos) {
    const newVertex = { pos: pos.slice(), children: [], parent: parentVertex };
    this.vertices.push(newVertex);

    const edgeName = String(this.counter++);
    const newEdge = { source: parentVertex, target: newVertex, name: edgeName };
    this.edges.push(newEdge);

    parentVertex.children.push(newVertex);

    const spatialLine = new SpatialLine([parentVertex.pos, newVertex.pos], edgeName);
    this.rstarTree.insert(spatialLine.boundingBox, spatialLine);

    return newVertex;
  }

  insertVertexOnEdge(vertexPos, edgeIdx) {
    const currentEdge = this.edges[edgeIdx];
    const currentSource = currentEdge.source;
    const currentTarget = currentEdge.target;
    const nameToDelete = currentEdge.name;

    const spatialLineToDelete = new SpatialLine([currentSource.pos, currentTarget.pos], nameToDelete);
    this.rstarTree.delete(spatialLineToDelete.boundingBox, spatialLineToDelete);

    this.edges.splice(edgeIdx, 1);

    // Update parent/child links
    currentSource.children = currentSource.children.filter((c) => c !== currentTarget);

    const newVertex = { pos: vertexPos.slice(), children: [currentTarget], parent: currentSource };
    this.vertices.push(newVertex);

    currentTarget.parent = newVertex;
    currentSource.children.push(newVertex);

    const edgeFromSource = { source: currentSource, target: newVertex, name: String(this.counter++) };
    const edgeToTarget = { source: newVertex, target: currentTarget, name: String(this.counter++) };
    this.edges.push(edgeFromSource, edgeToTarget);

    const lineFromSource = new SpatialLine([currentSource.pos, newVertex.pos], edgeFromSource.name);
    this.rstarTree.insert(lineFromSource.boundingBox, lineFromSource);
    const lineToTarget = new SpatialLine([newVertex.pos, currentTarget.pos], edgeToTarget.name);
    this.rstarTree.insert(lineToTarget.boundingBox, lineToTarget);

    return { newVertex, edgeFromSource, edgeToTarget };
  }

  getDescendantNumber(vertex) {
    if (!vertex.children.length) return 0;
    return vertex.children.reduce((acc, v) => acc + 1 + this.getDescendantNumber(v), 0);
  }

  getMaxHeight(vertex) {
    if (!vertex.children.length) return 0;
    return Math.max(...vertex.children.map((v) => 1 + this.getMaxHeight(v)));
  }

  vs() {
    return this.vertices;
  }

  es() {
    return this.edges;
  }
}

function euclideanDist(a, b) {
  return Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2);
}

function norm(v) {
  return Math.sqrt(v[0] * v[0] + v[1] * v[1]);
}

function distsToLines(pos, lines) {
  const source = lines[0];
  const target = lines[1];
  const vPos = [pos[0] - source[0], pos[1] - source[1]];
  const vTarget = [target[0] - source[0], target[1] - source[1]];
  const vTargetNorm = norm(vTarget);
  const vTargetNormalized = [vTarget[0] / vTargetNorm, vTarget[1] / vTargetNorm];
  const lambdas = vTargetNormalized[0] * vPos[0] + vTargetNormalized[1] * vPos[1];
  const lambdasClip = Math.min(Math.max(lambdas, 0), vTargetNorm);

  const closestPoint = [source[0] + vTargetNormalized[0] * lambdasClip, source[1] + vTargetNormalized[1] * lambdasClip];
  return norm([pos[0] - closestPoint[0], pos[1] - closestPoint[1]]);
}

function getClosestLineIdxAndPos(pos, tree) {
  const nearest = tree.rstarTree.knearest([pos[0], pos[1]], 1)[0];
  const closestLine = nearest[1];
  const closestEdgeIdx = tree.es().findIndex((e) => e.name === closestLine.id);

  const source = closestLine.line[0];
  const target = closestLine.line[1];
  const vPos = [pos[0] - source[0], pos[1] - source[1]];
  const vTarget = [target[0] - source[0], target[1] - source[1]];
  const vTargetNorm = norm(vTarget);
  const vTargetNormalized = [vTarget[0] / vTargetNorm, vTarget[1] / vTargetNorm];
  const lambdas = vTargetNormalized[0] * vPos[0] + vTargetNormalized[1] * vPos[1];
  const lambdasClip = Math.min(Math.max(lambdas, 0), vTargetNorm);
  const closestPos = [source[0] + vTargetNormalized[0] * lambdasClip, source[1] + vTargetNormalized[1] * lambdasClip];

  return [closestEdgeIdx, lambdasClip, closestPos];
}

function seededRng(seed) {
  let s = seed >>> 0;
  return function rng() {
    s += 0x6d2b79f5;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function getRndPos(rng) {
  return [rng() * 2 - 1, rng() * 2 - 1];
}

function makeTree(startPos, maxStepSize, seed, maxit) {
  const t = new Tree(startPos);
  const rng = seededRng(seed);

  const frac = 0.3;
  const minCoef = 0.8;
  const midCoef = 0.6;
  const maxCoef = 0.6;
  const coef = [];
  const first = Math.floor(frac * maxit);
  const second = Math.floor((1 - frac) * maxit + 5);
  for (let i = 0; i < first; i += 1) {
    coef.push(minCoef + (midCoef - minCoef) * (i / Math.max(1, first - 1)));
  }
  for (let i = 0; i < second; i += 1) {
    coef.push(midCoef + (maxCoef - midCoef) * (i / Math.max(1, second - 1)));
  }

  for (let i = 0; i < maxit; i += 1) {
    const newRndPos = getRndPos(rng);
    if (norm(newRndPos) > 1) {
      continue;
    }

    let connVertex;
    let vecSourceTarget = null;
    if (t.es().length > 0) {
      const [closestLineIdx, lambdaVal, closestPos] = getClosestLineIdxAndPos(newRndPos, t);
      const closestEdge = t.es()[closestLineIdx];
      const sourcePos = closestEdge.source.pos;
      const targetPos = closestEdge.target.pos;
      const closestEdgeLength = euclideanDist(sourcePos, targetPos);
      vecSourceTarget = [targetPos[0] - sourcePos[0], targetPos[1] - sourcePos[1]];
      const smallestDistToTree = norm([newRndPos[0] - closestPos[0], newRndPos[1] - closestPos[1]]);

      const updatedLambda = Math.max(0, lambdaVal - smallestDistToTree);
      if (lambdaVal >= closestEdgeLength - 1e-6) {
        connVertex = closestEdge.target;
      } else if (updatedLambda === 0) {
        connVertex = closestEdge.source;
      } else {
        const connectionVertexPos = [
          sourcePos[0] + updatedLambda * vecSourceTarget[0],
          sourcePos[1] + updatedLambda * vecSourceTarget[1],
        ];
        connVertex = t.insertVertexOnEdge(connectionVertexPos, closestLineIdx).newVertex;
      }
    } else {
      connVertex = t.vs()[0];
    }

    const connPos = connVertex.pos;
    let newTargetPos;
    if (t.es().length > 0 && vecSourceTarget) {
      const p = coef[i] ?? coef[coef.length - 1];
      const vecToNewRndPos = [
        newRndPos[0] - connPos[0],
        newRndPos[1] - connPos[1],
      ];
      const vecToNewRndPosNorm = norm(vecToNewRndPos) || 1;
      vecToNewRndPos[0] /= vecToNewRndPosNorm;
      vecToNewRndPos[1] /= vecToNewRndPosNorm;

      const biasVecNorm = norm(vecSourceTarget) || 1;
      const biasVector = [vecSourceTarget[0] / biasVecNorm, vecSourceTarget[1] / biasVecNorm];

      newTargetPos = [
        connPos[0] + (p * biasVector[0] + (1 - p) * vecToNewRndPos[0]),
        connPos[1] + (p * biasVector[1] + (1 - p) * vecToNewRndPos[1]),
      ];
    } else {
      newTargetPos = newRndPos;
    }

    const connToTargetVec = [newTargetPos[0] - connPos[0], newTargetPos[1] - connPos[1]];
    const connToTargetDist = norm(connToTargetVec);
    const dirVec = connToTargetDist === 0 ? [0, 0] : [connToTargetVec[0] / connToTargetDist, connToTargetVec[1] / connToTargetDist];

    const connToNewRndPosDist = norm([newRndPos[0] - connPos[0], newRndPos[1] - connPos[1]]);
    const stepSize = Math.min(connToNewRndPosDist, maxStepSize);
    const newPos = [connPos[0] + dirVec[0] * stepSize, connPos[1] + dirVec[1] * stepSize];

    t.addChild(connVertex, newPos);
  }

  return t;
}

if (typeof window !== "undefined") {
  window.makeTree = makeTree;
  window.FRAME = FRAME;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { makeTree, Tree, SpatialLine, FRAME, distsToLines, euclideanDist, norm };
}
