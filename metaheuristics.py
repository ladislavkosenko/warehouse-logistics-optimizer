import math
import random
from typing import Dict, List, Tuple
from warehouse_graph import Node


def aco_tsp(
    depot: Node,
    targets: List[Node],
    dist_matrix: Dict[Tuple[Node, Node], float],
    num_ants: int = 20,
    num_iterations: int = 45,
    alpha: float = 1.0,
    beta: float = 2.5,
    evaporation_rate: float = 0.5,
    q: float = 100.0,
    seed: int = 42,
) -> Tuple[List[Node], List[float]]:
    """
    Мурашиний алгоритм (Ant Colony Optimization) з елітарним оновленням феромонів
    для оптимізації порядку обходу комірок складу.
    Повертає: (найкраща послідовність вершин, історія збіжності по ітераціях).
    """
    if not targets:
        return [depot, depot], [0.0]
    if len(targets) == 1:
        seq = [depot, targets[0], depot]
        d = dist_matrix.get((depot, targets[0]), math.inf) + dist_matrix.get((targets[0], depot), math.inf)
        return seq, [d]

    rng = random.Random(seed)
    nodes = [depot] + list(targets)
    n = len(nodes)

    # Початковий рівень феромонів на всіх ребрах
    pheromone: Dict[Tuple[Node, Node], float] = {
        (u, v): 1.0 for u in nodes for v in nodes if u != v
    }

    best_sequence: List[Node] = [depot] + list(targets) + [depot]
    best_distance: float = math.inf
    convergence_history: List[float] = []

    for _ in range(num_iterations):
        ant_routes: List[Tuple[List[Node], float]] = []

        for _ in range(num_ants):
            unvisited = list(targets)
            current = depot
            route = [depot]
            total_dist = 0.0
            valid = True

            while unvisited:
                probabilities: List[float] = []
                for cand in unvisited:
                    d = dist_matrix.get((current, cand), math.inf)
                    if math.isinf(d):
                        probabilities.append(0.0)
                    else:
                        tau = pheromone[(current, cand)] ** alpha
                        eta = (1.0 / max(d, 0.1)) ** beta
                        probabilities.append(tau * eta)

                prob_sum = sum(probabilities)
                if prob_sum == 0.0:
                    valid = False
                    break

                # Вибір наступної вершини методом рулетки
                r = rng.random() * prob_sum
                acc = 0.0
                chosen = unvisited[-1]
                for cand, p in zip(unvisited, probabilities):
                    acc += p
                    if acc >= r:
                        chosen = cand
                        break

                total_dist += dist_matrix[(current, chosen)]
                route.append(chosen)
                unvisited.remove(chosen)
                current = chosen

            if not valid:
                continue

            return_dist = dist_matrix.get((current, depot), math.inf)
            if math.isinf(return_dist):
                continue

            total_dist += return_dist
            route.append(depot)
            ant_routes.append((route, total_dist))

            if total_dist < best_distance:
                best_distance = total_dist
                best_sequence = route

        # Випаровування феромонів
        for edge in pheromone:
            pheromone[edge] *= (1.0 - evaporation_rate)
            if pheromone[edge] < 1e-6:
                pheromone[edge] = 1e-6

        # Відкладання феромонів мурахами
        for route, dist in ant_routes:
            if dist > 0 and not math.isinf(dist):
                deposit = q / dist
                for i in range(len(route) - 1):
                    edge = (route[i], route[i + 1])
                    if edge in pheromone:
                        pheromone[edge] += deposit

        # Елітарне підсилення найкращого знайденого маршруту
        if not math.isinf(best_distance) and best_distance > 0:
            elite_deposit = (2.0 * q) / best_distance
            for i in range(len(best_sequence) - 1):
                edge = (best_sequence[i], best_sequence[i + 1])
                if edge in pheromone:
                    pheromone[edge] += elite_deposit

        convergence_history.append(best_distance)

    return best_sequence, convergence_history