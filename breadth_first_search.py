from collections import deque

def breadth_first_search(graph, start):
    """
    Breadth-First Search for exploring road networks.
    """
    visited = set()
    queue = deque([start])
    visited.add(start)
    
    traversal_order = []

    while queue:
        vertex = queue.popleft()
        traversal_order.append(vertex)

        for neighbor in graph.get(vertex, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
                
    return traversal_order

if __name__ == "__main__":
    road_network = {
        'Intersection_A': ['Intersection_B', 'Intersection_C'],
        'Intersection_B': ['Intersection_A', 'Intersection_D', 'Intersection_E'],
        'Intersection_C': ['Intersection_A', 'Intersection_F'],
        'Intersection_D': ['Intersection_B'],
        'Intersection_E': ['Intersection_B', 'Intersection_F'],
        'Intersection_F': ['Intersection_C', 'Intersection_E']
    }
    
    print("BFS Traversal of Road Network:")
    print(breadth_first_search(road_network, 'Intersection_A'))
