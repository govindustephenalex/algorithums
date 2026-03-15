import heapq

class Node:
    def __init__(self, position, parent=None):
        self.position = position
        self.parent = parent
        self.g = 0  # Distance to start node
        self.h = 0  # Heuristic (distance to goal)
        self.f = 0  # Total cost

    def __eq__(self, other):
        return self.position == other.position
    
    def __lt__(self, other):
        return self.f < other.f

def heuristic(a, b):
    # Manhattan distance
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def a_star_search(maze, start, end):
    """
    A* Search Algorithm for faster route search using heuristics.
    """
    start_node = Node(start)
    end_node = Node(end)

    open_list = []
    closed_list = set()

    heapq.heappush(open_list, start_node)

    while open_list:
        current_node = heapq.heappop(open_list)
        closed_list.add(current_node.position)

        if current_node == end_node:
            path = []
            current = current_node
            while current is not None:
                path.append(current.position)
                current = current.parent
            return path[::-1] # Return reversed path

        # Generate children (4-way connectivity)
        for move in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            node_position = (current_node.position[0] + move[0], current_node.position[1] + move[1])

            # Make sure within range and walkable
            if (node_position[0] > (len(maze) - 1) or node_position[0] < 0 or
                node_position[1] > (len(maze[len(maze)-1]) - 1) or node_position[1] < 0):
                continue
            
            if maze[node_position[0]][node_position[1]] != 0:
                continue

            if node_position in closed_list:
                continue

            new_node = Node(node_position, current_node)
            new_node.g = current_node.g + 1
            new_node.h = heuristic(new_node.position, end_node.position)
            new_node.f = new_node.g + new_node.h

            # Check if new node is already in open list with a lower f score
            if any(open_node for open_node in open_list if new_node == open_node and new_node.g > open_node.g):
                continue

            heapq.heappush(open_list, new_node)

    return None

if __name__ == '__main__':
    grid = [[0, 0, 0, 0, 1],
            [1, 1, 0, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0]]
    start = (0, 0)
    end = (4, 4)
    path = a_star_search(grid, start, end)
    print(f"A* Path: {path}")
