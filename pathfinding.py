import heapq
import math
from typing import Dict, List, Tuple, Optional
from warehouse_graph import WarehouseGraph, Node


def manhattan_heuristic(a: Node, b: Node, step_distance_m: float = 1.5) -> float:
    """
    Манхеттенська відстань (допустима евристика для прямокутної сітки складу).
    """
    return (abs(a[0] - b[0]) + abs(a[1] - b[1])) * step_distance_m


def _reconstruct_path(came_from: Dict[Node, Optional[Node]], goal: Node) -> List[Node]:
    """Відновлює маршрут від кінцевої вершини до початкової."""
    path: List[Node] = []
    current: Optional[Node] = goal
    while current is not None:
        path.append(current)
        current = came_from.get(current)
    path.reverse()
    return path


def dijkstra(
    graph: WarehouseGraph, start: Node, goal: Node
) -> Tuple[List[Node], float, int]:
    """
    Пошук найкоротшого шляху алгоритмом Дейкстри.
    Повертає: (маршрут, довжина в метрах, кількість відвіданих вершин).
    """
    if start == goal:
        return [start], 0.0, 1

    pq: List[Tuple[float, Node]] = [(0.0, start)]
    distances: Dict[Node, float] = {start: 0.0}
    came_from: Dict[Node, Optional[Node]] = {start: None}
    visited_count = 0

    while pq:
        current_dist, current = heapq.heappop(pq)

        if current_dist > distances.get(current, math.inf):
            continue

        visited_count += 1

        if current == goal:
            return _reconstruct_path(came_from, goal), current_dist, visited_count

        for neighbor, weight in graph.get_neighbors(current):
            new_dist = current_dist + weight
            if new_dist < distances.get(neighbor, math.inf):
                distances[neighbor] = new_dist
                came_from[neighbor] = current
                heapq.heappush(pq, (new_dist, neighbor))

    # Якщо шлях не знайдено (наприклад, через блокування проходів)
    return [], math.inf, visited_count


def a_star(
    graph: WarehouseGraph, start: Node, goal: Node
) -> Tuple[List[Node], float, int]:
    """
    Пошук найкоротшого шляху алгоритмом A* з манхеттенською евристикою.
    Повертає: (маршрут, довжина в метрах, кількість відвіданих вершин).
    """
    if start == goal:
        return [start], 0.0, 1

    start_h = manhattan_heuristic(start, goal, graph.step_distance_m)
    pq: List[Tuple[float, float, Node]] = [(start_h, 0.0, start)]
    g_score: Dict[Node, float] = {start: 0.0}
    came_from: Dict[Node, Optional[Node]] = {start: None}
    visited_count = 0

    while pq:
        _, current_g, current = heapq.heappop(pq)

        if current_g > g_score.get(current, math.inf):
            continue

        visited_count += 1

        if current == goal:
            return _reconstruct_path(came_from, goal), current_g, visited_count

        for neighbor, weight in graph.get_neighbors(current):
            tentative_g = current_g + weight
            if tentative_g < g_score.get(neighbor, math.inf):
                g_score[neighbor] = tentative_g
                f_score = tentative_g + manhattan_heuristic(
                    neighbor, goal, graph.step_distance_m
                )
                came_from[neighbor] = current
                heapq.heappush(pq, (f_score, tentative_g, neighbor))

    return [], math.inf, visited_count


def compute_distance_matrix(
    graph: WarehouseGraph, nodes: List[Node], algorithm: str = "astar"
) -> Tuple[Dict[Tuple[Node, Node], float], Dict[Tuple[Node, Node], List[Node]], int]:
    """
    Обчислює матрицю найкоротших відстаней та шляхів між усіма парами заданих вершин.
    """
    unique_nodes = list(dict.fromkeys(nodes))
    solver = a_star if algorithm == "astar" else dijkstra

    dist_matrix: Dict[Tuple[Node, Node], float] = {}
    path_matrix: Dict[Tuple[Node, Node], List[Node]] = {}
    total_visited = 0

    for u in unique_nodes:
        for v in unique_nodes:
            if u == v:
                dist_matrix[(u, v)] = 0.0
                path_matrix[(u, v)] = [u]
            else:
                path, dist, visited = solver(graph, u, v)
                dist_matrix[(u, v)] = dist
                path_matrix[(u, v)] = path
                total_visited += visited

    return dist_matrix, path_matrix, total_visited


if __name__ == "__main__":
    wh = WarehouseGraph(num_aisles=6, aisle_length=12, has_middle_cross_aisle=True)
    start_node = wh.depot
    target_slot = list(wh.storage_slots.keys())[-1]
    goal_node = wh.storage_slots[target_slot]["access_node"]

    d_path, d_dist, d_visited = dijkstra(wh, start_node, goal_node)
    a_path, a_dist, a_visited = a_star(wh, start_node, goal_node)

    print(f"Маршрут: {start_node} -> {goal_node} (комірка {target_slot})")
    print(f"Дейкстра: довжина = {d_dist:.1f} м, відвідано вершин = {d_visited}")
    print(f"A*:       довжина = {a_dist:.1f} м, відвідано вершин = {a_visited}")