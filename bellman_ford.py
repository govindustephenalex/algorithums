class Graph:
    def __init__(self, vertices):
        self.V = vertices 
        self.graph = []

    def add_edge(self, u, v, w):
        self.graph.append([u, v, w])

    def bellman_ford(self, src):
        """
        Bellman-Ford Algorithm for calculating paths with varying weights (including negative weights).
        """
        distances = {i: float("Inf") for i in range(self.V)}
        distances[src] = 0

        # Relax all edges |V| - 1 times.
        for _ in range(self.V - 1):
            for u, v, w in self.graph:
                if distances[u] != float("Inf") and distances[u] + w < distances[v]:
                    distances[v] = distances[u] + w

        # Check for negative-weight cycles
        for u, v, w in self.graph:
            if distances[u] != float("Inf") and distances[u] + w < distances[v]:
                print("Graph contains negative weight cycle")
                return None

        return distances

if __name__ == '__main__':
    g = Graph(5)
    g.add_edge(0, 1, -1)
    g.add_edge(0, 2, 4)
    g.add_edge(1, 2, 3)
    g.add_edge(1, 3, 2)
    g.add_edge(1, 4, 2)
    g.add_edge(3, 2, 5)
    g.add_edge(3, 1, 1)
    g.add_edge(4, 3, -3)

    distances = g.bellman_ford(0)
    print("Vertex Distances from Source (0):")
    for i in range(g.V):
        print(f"Vertex {i}: {distances[i]}")
