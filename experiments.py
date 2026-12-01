import math
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple
import pandas as pd

from warehouse_graph import WarehouseGraph, Node
from routing import plan_picking_route

STRATEGIES = ["order_list", "s_shape", "nearest_neighbor", "two_opt", "aco"]
STRATEGY_LABELS = {
    "order_list": "Базовий (за списком)",
    "s_shape": "S-подібний обхід",
    "nearest_neighbor": "Найближчий сусід",
    "two_opt": "Локальний пошук (NN + 2-opt)",
    "aco": "Мурашиний алгоритм (ACO)",
}


def run_benchmark(
    graph: WarehouseGraph,
    order_sizes: Iterable[int] = (5, 15, 30),
    trials: int = 5,
    path_algorithm: str = "astar",
    cart_capacity_kg: Optional[float] = None,
    use_abc_demand: bool = True,
    aco_iterations: int = 35,
) -> pd.DataFrame:
    """
    Порівнює всі 5 стратегій маршрутизації на серії тестових замовлень.
    """
    rows: List[dict] = []

    for size in order_sizes:
        if size > len(graph.storage_slots):
            continue

        for trial in range(trials):
            seed = 1000 * size + trial
            order = graph.generate_random_order(
                size, seed=seed, use_abc_demand=use_abc_demand
            )

            trial_results = {}
            for strat in STRATEGIES:
                res = plan_picking_route(
                    graph,
                    order,
                    strategy=strat,
                    path_algorithm=path_algorithm,
                    cart_capacity_kg=cart_capacity_kg,
                    aco_iterations=aco_iterations,
                )
                trial_results[strat] = res

            base_dist = trial_results["order_list"]["distance_m"]
            s_dist = trial_results["s_shape"]["distance_m"]

            for strat in STRATEGIES:
                res = trial_results[strat]
                dist = res["distance_m"]
                if math.isinf(dist) or math.isinf(base_dist) or base_dist == 0:
                    saving_vs_base = 0.0
                    saving_vs_s = 0.0
                else:
                    saving_vs_base = (1.0 - dist / base_dist) * 100.0
                    saving_vs_s = (1.0 - dist / s_dist) * 100.0 if s_dist > 0 else 0.0

                rows.append(
                    {
                        "Розмір замовлення": size,
                        "Стратегія": STRATEGY_LABELS[strat],
                        "Рейсів": res["num_trips"],
                        "Довжина маршруту (м)": dist,
                        "Час розрахунку (мс)": res["elapsed_ms"],
                        "Економія vs базовий (%)": saving_vs_base,
                        "Економія vs S-подібний (%)": saving_vs_s,
                    }
                )

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["Розмір замовлення", "Стратегія"], as_index=False)
        .mean(numeric_only=True)
        .round(2)
    )
    return summary


def compare_pathfinding(
    graph: WarehouseGraph,
    order_sizes: Iterable[int] = (5, 15, 30),
    trials: int = 5,
    use_abc_demand: bool = True,
) -> pd.DataFrame:
    """
    Порівнює алгоритми пошуку найкоротшого шляху (Дейкстра vs A*).
    """
    rows: List[dict] = []

    for size in order_sizes:
        if size > len(graph.storage_slots):
            continue

        for trial in range(trials):
            seed = 5000 * size + trial
            order = graph.generate_random_order(
                size, seed=seed, use_abc_demand=use_abc_demand
            )

            for algo, label in [("dijkstra", "Дейкстра"), ("astar", "A* (манхеттен)")]:
                res = plan_picking_route(
                    graph, order, strategy="two_opt", path_algorithm=algo
                )
                rows.append(
                    {
                        "Розмір замовлення": size,
                        "Алгоритм пошуку": label,
                        "Довжина маршруту (м)": res["distance_m"],
                        "Відвідано вершин": res["visited_nodes"],
                        "Час розрахунку (мс)": res["elapsed_ms"],
                    }
                )

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["Розмір замовлення", "Алгоритм пошуку"], as_index=False)
        .mean(numeric_only=True)
        .round(2)
    )
    return summary


def simulate_slotting_and_heatmap(
    num_aisles: int,
    aisle_length: int,
    has_middle_cross_aisle: bool,
    step_distance_m: float,
    one_way_aisles: bool,
    blocked_nodes: set,
    num_orders: int = 25,
    order_size: int = 15,
    routing_strategy: str = "two_opt",
    cart_capacity_kg: Optional[float] = 100.0,
) -> Tuple[pd.DataFrame, Dict[str, Counter]]:
    """
    Симулює потік замовлень для порівняння хаотичного розміщення товарів
    та оптимізованого ABC-слотингу. Збирає інтенсивність трафіку для теплової карти.
    """
    rows: List[dict] = []
    traffic_by_slotting: Dict[str, Counter] = {
        "random": Counter(),
        "abc_optimized": Counter(),
    }

    for slotting, label in [
        ("random", "Хаотичне розміщення"),
        ("abc_optimized", "Оптимізований ABC-слотинг"),
    ]:
        wh = WarehouseGraph(
            num_aisles=num_aisles,
            aisle_length=aisle_length,
            has_middle_cross_aisle=has_middle_cross_aisle,
            step_distance_m=step_distance_m,
            one_way_aisles=one_way_aisles,
            slotting_strategy=slotting,
            slotting_seed=42,
        )
        for b in blocked_nodes:
            wh.block_node(b)

        total_dist = 0.0
        total_trips = 0
        valid_orders = 0

        for i in range(num_orders):
            order = wh.generate_random_order(
                order_size, seed=7000 + i, use_abc_demand=True
            )
            res = plan_picking_route(
                wh,
                order,
                strategy=routing_strategy,
                path_algorithm="astar",
                cart_capacity_kg=cart_capacity_kg,
            )
            if not math.isinf(res["distance_m"]):
                total_dist += res["distance_m"]
                total_trips += res["num_trips"]
                valid_orders += 1
                traffic_by_slotting[slotting].update(res["node_traffic"])

        avg_dist = total_dist / valid_orders if valid_orders else 0.0
        avg_trips = total_trips / valid_orders if valid_orders else 0.0
        rows.append(
            {
                "Стратегія розміщення": label,
                "Оброблено замовлень": valid_orders,
                "Середня довжина маршруту (м)": round(avg_dist, 2),
                "Сумарний пробіг (м)": round(total_dist, 1),
                "Середня к-сть рейсів": round(avg_trips, 2),
            }
        )

    return pd.DataFrame(rows), traffic_by_slotting


if __name__ == "__main__":
    wh = WarehouseGraph(num_aisles=6, aisle_length=12, slotting_strategy="abc_optimized")
    print("Запуск бенчмарку (5 стратегій)...")
    bench_df = run_benchmark(wh, order_sizes=(5, 15, 30), trials=5, cart_capacity_kg=100.0)
    print(bench_df.to_string(index=False))
    bench_df.to_csv("benchmark_results.csv", index=False, encoding="utf-8-sig")
    print("Збережено у benchmark_results.csv")