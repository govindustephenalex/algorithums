INF = float('inf')

def floyd_warshall(graph):
    """
    Floyd-Warshall Algorithm for full map all-pairs shortest path calculation.
    """
    V = len(graph)
    # Initialize distances to graph weights
    dist = list(map(lambda i: list(map(lambda j: j, i)), graph))

    for k in range(V):
        for i in range(V):
            for j in range(V):
                dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
                
    return dist

if __name__ == "__main__":
    graph = [[0, 5, INF, 10],
             [INF, 0, 3, INF],
             [INF, INF, 0,   1],
             [INF, INF, INF, 0]]
    
    print("Shortest distance matrix:")
    result = floyd_warshall(graph)
    for row in result:
        print(["INF" if val == INF else val for val in row])
