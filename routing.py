import math
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

from warehouse_graph import WarehouseGraph, Node
from pathfinding import compute_distance_matrix
from metaheuristics import aco_tsp


def _calculate_route_distance(
    sequence: List[Node], dist_matrix: Dict[Tuple[Node, Node], float]
) -> float:
    total = 0.0
    for i in range(len(sequence) - 1):
        d = dist_matrix.get((sequence[i], sequence[i + 1]), math.inf)
        if math.isinf(d):
            return math.inf
        total += d
    return total


def _expand_full_path(
    sequence: List[Node], path_matrix: Dict[Tuple[Node, Node], List[Node]]
) -> List[Node]:
    full_path: List[Node] = []
    for i in range(len(sequence) - 1):
        segment = path_matrix.get((sequence[i], sequence[i + 1]), [])
        if not segment:
            return []
        if i == 0:
            full_path.extend(segment)
        else:
            full_path.extend(segment[1:])
    return full_path


def _s_shape_sequence(depot: Node, targets: List[Node]) -> List[Node]:
    by_aisle: Dict[int, List[Node]] = {}
    for node in targets:
        by_aisle.setdefault(node[0], []).append(node)

    ordered: List[Node] = []
    for idx, x in enumerate(sorted(by_aisle.keys())):
        aisle_nodes = sorted(by_aisle[x], key=lambda n: n[1], reverse=(idx % 2 == 1))
        ordered.extend(aisle_nodes)

    return [depot] + ordered + [depot]


def _nearest_neighbor_sequence(
    depot: Node,
    targets: List[Node],
    dist_matrix: Dict[Tuple[Node, Node], float],
) -> List[Node]:
    unvisited = list(targets)
    sequence = [depot]
    current = depot

    while unvisited:
        next_node = min(
            unvisited,
            key=lambda n: dist_matrix.get((current, n), math.inf),
        )
        sequence.append(next_node)
        unvisited.remove(next_node)
        current = next_node

    sequence.append(depot)
    return sequence


def _two_opt_improve(
    sequence: List[Node],
    dist_matrix: Dict[Tuple[Node, Node], float],
) -> List[Node]:
    best = list(sequence)
    best_dist = _calculate_route_distance(best, dist_matrix)
    if math.isinf(best_dist):
        return best

    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                candidate = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                cand_dist = _calculate_route_distance(candidate, dist_matrix)
                if cand_dist + 1e-9 < best_dist:
                    best = candidate
                    best_dist = cand_dist
                    improved = True
    return best


def _split_into_trips_cvrp(
    depot: Node,
    ordered_targets: List[Node],
    node_weights: Dict[Node, float],
    cart_capacity_kg: Optional[float],
) -> List[List[Node]]:
    """
    Розбиває загальний маршрут на окремі рейси з урахуванням
    вантажопідйомності візка (підхід Route-First, Cluster-Second).
    """
    if not ordered_targets:
        return [[depot, depot]]

    if cart_capacity_kg is None or cart_capacity_kg <= 0:
        return [[depot] + ordered_targets + [depot]]

    trips: List[List[Node]] = []
    current_trip: List[Node] = []
    current_load = 0.0

    for node in ordered_targets:
        w = node_weights.get(node, 0.0)
        if current_trip and (current_load + w > cart_capacity_kg + 1e-9):
            trips.append([depot] + current_trip + [depot])
            current_trip = [node]
            current_load = w
        else:
            current_trip.append(node)
            current_load += w

    if current_trip:
        trips.append([depot] + current_trip + [depot])

    return trips


def plan_picking_route(
    graph: WarehouseGraph,
    order_slots: List[str],
    strategy: str = "two_opt",
    path_algorithm: str = "astar",
    cart_capacity_kg: Optional[float] = None,
    aco_iterations: int = 45,
) -> Dict:
    """
    Будує маршрут комплектування замовлення з підтримкою 5 стратегій
    та обмеження вантажопідйомності (CVRP).
    strategy: 'order_list' | 's_shape' | 'nearest_neighbor' | 'two_opt' | 'aco'
    """
    t_start = time.perf_counter()

    # Групуємо комірки за точками доступу та підсумовуємо вагу
    targets: List[Node] = []
    node_slots: Dict[Node, List[str]] = {}
    node_weights: Dict[Node, float] = {}

    for slot_id in order_slots:
        if slot_id not in graph.storage_slots:
            continue
        info = graph.storage_slots[slot_id]
        access = info["access_node"]
        if access == graph.depot:
            continue
        if access not in node_slots:
            targets.append(access)
            node_slots[access] = []
            node_weights[access] = 0.0
        node_slots[access].append(slot_id)
        node_weights[access] += info["weight_kg"]

    all_nodes = [graph.depot] + targets
    dist_matrix, path_matrix, visited_nodes = compute_distance_matrix(
        graph, all_nodes, algorithm=path_algorithm
    )

    convergence_history: List[float] = []

    if strategy == "order_list":
        giant_seq = [graph.depot] + targets + [graph.depot]
    elif strategy == "s_shape":
        giant_seq = _s_shape_sequence(graph.depot, targets)
    elif strategy == "nearest_neighbor":
        giant_seq = _nearest_neighbor_sequence(graph.depot, targets, dist_matrix)
    elif strategy == "two_opt":
        nn_seq = _nearest_neighbor_sequence(graph.depot, targets, dist_matrix)
        giant_seq = _two_opt_improve(nn_seq, dist_matrix)
    elif strategy == "aco":
        giant_seq, convergence_history = aco_tsp(
            graph.depot,
            targets,
            dist_matrix,
            num_iterations=aco_iterations,
        )
    else:
        raise ValueError(f"Невідома стратегія: {strategy}")

    # Відкидаємо початковий і кінцевий depot для розбиття на рейси
    ordered_targets = giant_seq[1:-1] if len(giant_seq) >= 2 else []
    trip_sequences = _split_into_trips_cvrp(
        graph.depot, ordered_targets, node_weights, cart_capacity_kg
    )

    # Оптимізуємо кожен окремий рейс додатково, якщо їх більше одного
    trips_info: List[Dict] = []
    total_distance = 0.0
    combined_full_path: List[Node] = []
    picking_list: List[Dict] = []
    step_num = 1

    for trip_idx, seq in enumerate(trip_sequences, start=1):
        trip_dist = _calculate_route_distance(seq, dist_matrix)
        trip_path = _expand_full_path(seq, path_matrix)
        trip_weight = round(sum(node_weights.get(n, 0.0) for n in seq[1:-1]), 2)

        if math.isinf(trip_dist):
            total_distance = math.inf
        elif not math.isinf(total_distance):
            total_distance += trip_dist

        if trip_path:
            if not combined_full_path:
                combined_full_path.extend(trip_path)
            else:
                combined_full_path.extend(trip_path[1:])

        trips_info.append(
            {
                "trip_number": trip_idx,
                "sequence": seq,
                "full_path": trip_path,
                "distance_m": round(trip_dist, 2) if not math.isinf(trip_dist) else math.inf,
                "weight_kg": trip_weight,
                "stops_count": len(seq) - 2,
            }
        )

        # Формуємо детальний маршрутний лист (Picking List)
        for node in seq[1:-1]:
            for sid in node_slots.get(node, []):
                s_info = graph.storage_slots[sid]
                picking_list.append(
                    {
                        "Крок": step_num,
                        "Рейс №": trip_idx,
                        "Комірка": sid,
                        "Клас ABC": s_info["abc_class"],
                        "Вага (кг)": s_info["weight_kg"],
                        "Точка доступу": f"({node[0]}, {node[1]})",
                    }
                )
                step_num += 1

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    node_traffic = dict(Counter(combined_full_path))

    return {
        "strategy": strategy,
        "path_algorithm": path_algorithm,
        "sequence": giant_seq,
        "full_path": combined_full_path,
        "distance_m": total_distance,
        "elapsed_ms": elapsed_ms,
        "visited_nodes": visited_nodes,
        "trips": trips_info,
        "num_trips": len(trips_info),
        "total_weight_kg": round(sum(node_weights.values()), 2),
        "picking_list": picking_list,
        "convergence_history": convergence_history,
        "node_traffic": node_traffic,
    }


if __name__ == "__main__":
    wh = WarehouseGraph(num_aisles=6, aisle_length=12, slotting_strategy="abc_optimized")
    order = wh.generate_random_order(18, seed=42, use_abc_demand=True)
    print(f"Замовлення: {len(order)} поз., сумарна вага: {wh.get_order_weight(order)} кг")
    print("Тест з обмеженням візка 80 кг:")

    for strat in ["order_list", "s_shape", "nearest_neighbor", "two_opt", "aco"]:
        res = plan_picking_route(
            wh, order, strategy=strat, path_algorithm="astar", cart_capacity_kg=80.0
        )
        print(
            f"{strat:18s} | рейсів: {res['num_trips']} "
            f"| довжина: {res['distance_m']:6.1f} м "
            f"| час: {res['elapsed_ms']:6.2f} мс"
        )