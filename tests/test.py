import igraph as ig
from igraph import Vertex, Edge


def main():
    g = ig.Graph(directed=True)

    v1 = g.add_vertex(name="v1")
    v2 = g.add_vertex(name="v2")
    e1 = g.add_edge(v1, v2)

    g.delete_edges(e1.index)

    v3 = g.add_vertex(name="v3")
    e2 = g.add_edge(v1, v3)
    e3 = g.add_edge(v3, v2)

    print(f"{v1.index=}, {v2.index=}, {v3.index=}")
    print("e2: ", (e2.source, e2.target))
    print("e3: ", (e3.source, e3.target))
    # print(g.summary())
    # print(g.get_edgelist())


if __name__ == "__main__":
    main()
