import random
from typing import Dict, List, Tuple, Set, Optional

Node = Tuple[int, int]  # Координати вершини (x, y)


class WarehouseGraph:
    """
    Графова модель складу з підтримкою ABC-слотингу, ваги товарів
    та експлуатаційних обмежень (односторонні проходи, блокування).
    """

    def __init__(
        self,
        num_aisles: int = 6,
        aisle_length: int = 12,
        has_middle_cross_aisle: bool = True,
        step_distance_m: float = 1.5,
        one_way_aisles: bool = False,
        slotting_strategy: str = "random",  # 'random' або 'abc_optimized'
        slotting_seed: int = 42,
    ):
        self.num_aisles = num_aisles
        self.aisle_length = aisle_length
        self.has_middle_cross_aisle = has_middle_cross_aisle
        self.step_distance_m = step_distance_m
        self.one_way_aisles = one_way_aisles
        self.slotting_strategy = slotting_strategy

        self.adjacency: Dict[Node, Dict[Node, float]] = {}
        self.node_types: Dict[Node, str] = {}
        # slot_id -> {'coord', 'access_node', 'abc_class', 'demand_weight', 'weight_kg'}
        self.storage_slots: Dict[str, Dict] = {}
        self.blocked_nodes: Set[Node] = set()

        self.depot: Node = (0, 0)
        self.width: int = 0
        self.height: int = 0

        self._build_layout()
        self.apply_slotting(strategy=slotting_strategy, seed=slotting_seed)

    def _build_layout(self) -> None:
        """Будує топологію складу: проходи, стелажі та ребра графа."""
        aisle_xs = [i * 3 for i in range(self.num_aisles)]
        self.width = aisle_xs[-1] + 1

        middle_y = (self.aisle_length // 2) + 1 if self.has_middle_cross_aisle else -1
        total_y = self.aisle_length + 2 + (1 if self.has_middle_cross_aisle else 0)
        self.height = total_y
        top_y = total_y - 1

        cross_ys = {0, top_y}
        if self.has_middle_cross_aisle:
            cross_ys.add(middle_y)

        # 1. Вершини проходів
        for y in range(total_y):
            for x in range(self.width):
                if y in cross_ys:
                    self._add_node((x, y), "cross_aisle")
                elif x in aisle_xs:
                    self._add_node((x, y), "aisle")

        self.depot = (0, 0)
        self.node_types[self.depot] = "depot"

        # 2. Ребра між сусідніми вершинами
        for (x, y) in list(self.adjacency.keys()):
            if y in cross_ys and (x + 1, y) in self.adjacency:
                self.add_edge((x, y), (x + 1, y), self.step_distance_m, bidirectional=True)

            if x in aisle_xs and (x, y + 1) in self.adjacency:
                aisle_idx = aisle_xs.index(x)
                if not self.one_way_aisles:
                    self.add_edge((x, y), (x, y + 1), self.step_distance_m, bidirectional=True)
                else:
                    if aisle_idx % 2 == 0:
                        self.add_edge((x, y), (x, y + 1), self.step_distance_m, bidirectional=False)
                    else:
                        self.add_edge((x, y + 1), (x, y), self.step_distance_m, bidirectional=False)

        # 3. Комірки зберігання (стелажі)
        rack_counter = 1
        for aisle_idx in range(self.num_aisles - 1):
            left_aisle_x = aisle_xs[aisle_idx]
            right_aisle_x = aisle_xs[aisle_idx + 1]
            left_rack_x = left_aisle_x + 1
            right_rack_x = right_aisle_x - 1

            for y in range(1, top_y):
                if y in cross_ys:
                    continue

                slot_l = f"R{rack_counter:02d}-L{y:02d}"
                self.storage_slots[slot_l] = {
                    "coord": (left_rack_x, y),
                    "access_node": (left_aisle_x, y),
                    "abc_class": "C",
                    "demand_weight": 1.0,
                    "weight_kg": 5.0,
                }

                slot_r = f"R{rack_counter:02d}-R{y:02d}"
                self.storage_slots[slot_r] = {
                    "coord": (right_rack_x, y),
                    "access_node": (right_aisle_x, y),
                    "abc_class": "C",
                    "demand_weight": 1.0,
                    "weight_kg": 5.0,
                }
            rack_counter += 1

    def apply_slotting(self, strategy: str = "random", seed: int = 42) -> None:
        """
        Призначає коміркам класи ABC (20% A, 30% B, 50% C) та вагу товару (2–18 кг).
        - 'abc_optimized': товари класу A розміщуються найближче до зони відвантаження.
        - 'random': хаотичне розміщення класів по всьому складу.
        """
        self.slotting_strategy = strategy
        rng = random.Random(seed)
        slot_ids = list(self.storage_slots.keys())
        n = len(slot_ids)

        # Призначаємо детерміновану вагу кожній комірці
        for sid in slot_ids:
            self.storage_slots[sid]["weight_kg"] = round(rng.uniform(2.0, 18.0), 1)

        if strategy == "abc_optimized":
            # Сортуємо комірки за манхеттенською відстанню до зони відвантаження
            ordered_slots = sorted(
                slot_ids,
                key=lambda s: (
                    abs(self.storage_slots[s]["access_node"][0] - self.depot[0])
                    + abs(self.storage_slots[s]["access_node"][1] - self.depot[1])
                ),
            )
        else:
            ordered_slots = list(slot_ids)
            rng.shuffle(ordered_slots)

        cut_a = max(1, int(0.20 * n))
        cut_b = max(cut_a + 1, int(0.50 * n))

        # Ваги попиту підібрані так, щоб A ≈ 80%, B ≈ 15%, C ≈ 5% звернень
        for idx, sid in enumerate(ordered_slots):
            if idx < cut_a:
                self.storage_slots[sid]["abc_class"] = "A"
                self.storage_slots[sid]["demand_weight"] = 16.0
            elif idx < cut_b:
                self.storage_slots[sid]["abc_class"] = "B"
                self.storage_slots[sid]["demand_weight"] = 2.0
            else:
                self.storage_slots[sid]["abc_class"] = "C"
                self.storage_slots[sid]["demand_weight"] = 0.4

    def _add_node(self, node: Node, node_type: str) -> None:
        if node not in self.adjacency:
            self.adjacency[node] = {}
            self.node_types[node] = node_type

    def add_edge(self, u: Node, v: Node, weight: float, bidirectional: bool = True) -> None:
        self.adjacency[u][v] = weight
        if bidirectional:
            self.adjacency[v][u] = weight

    def block_node(self, node: Node) -> None:
        if node != self.depot and node in self.adjacency:
            self.blocked_nodes.add(node)

    def unblock_node(self, node: Node) -> None:
        self.blocked_nodes.discard(node)

    def get_neighbors(self, node: Node) -> List[Tuple[Node, float]]:
        if node in self.blocked_nodes:
            return []
        return [
            (nbr, weight)
            for nbr, weight in self.adjacency.get(node, {}).items()
            if nbr not in self.blocked_nodes
        ]

    def generate_random_order(
        self,
        num_items: int,
        seed: Optional[int] = None,
        use_abc_demand: bool = True,
    ) -> List[str]:
        """
        Генерує замовлення. Якщо use_abc_demand=True, вибірка враховує
        нерівномірність попиту (принцип Парето 80/20).
        """
        rng = random.Random(seed)
        available = [
            sid
            for sid, info in self.storage_slots.items()
            if info["access_node"] not in self.blocked_nodes
        ]
        k = min(num_items, len(available))

        if not use_abc_demand:
            return rng.sample(available, k)

        # Зважена вибірка без повторень
        chosen: List[str] = []
        pool = list(available)
        weights = [self.storage_slots[s]["demand_weight"] for s in pool]

        for _ in range(k):
            picked = rng.choices(pool, weights=weights, k=1)[0]
            idx = pool.index(picked)
            chosen.append(picked)
            pool.pop(idx)
            weights.pop(idx)

        return chosen

    def get_order_weight(self, order_slots: List[str]) -> float:
        """Повертає сумарну вагу замовлення в кілограмах."""
        return round(
            sum(self.storage_slots[s]["weight_kg"] for s in order_slots if s in self.storage_slots),
            2,
        )


if __name__ == "__main__":
    wh = WarehouseGraph(slotting_strategy="abc_optimized")
    order = wh.generate_random_order(10, seed=42, use_abc_demand=True)
    classes = [wh.storage_slots[s]["abc_class"] for s in order]
    print(f"Замовлення (10 поз.): {order}")
    print(f"Класи ABC у замовленні: {classes}")
    print(f"Сумарна вага замовлення: {wh.get_order_weight(order)} кг")