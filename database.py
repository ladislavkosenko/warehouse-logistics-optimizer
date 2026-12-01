import sqlite3
from datetime import datetime
from typing import List, Optional, Tuple
import pandas as pd

DB_PATH = "warehouse_history.db"


def init_db(db_path: str = DB_PATH) -> None:
    """Ініціалізує базу даних SQLite та створює таблицю історії розрахунків."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS route_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                slotting_strategy TEXT NOT NULL,
                path_algorithm TEXT NOT NULL,
                routing_strategy TEXT NOT NULL,
                order_size INTEGER NOT NULL,
                total_weight_kg REAL NOT NULL,
                cart_capacity_kg REAL,
                num_trips INTEGER NOT NULL,
                distance_m REAL NOT NULL,
                elapsed_ms REAL NOT NULL
            )
            """
        )
        conn.commit()


def save_calculation(
    slotting_strategy: str,
    path_algorithm: str,
    routing_strategy: str,
    order_size: int,
    total_weight_kg: float,
    cart_capacity_kg: Optional[float],
    num_trips: int,
    distance_m: float,
    elapsed_ms: float,
    db_path: str = DB_PATH,
) -> None:
    """Зберігає результат розрахунку маршруту в базу даних."""
    init_db(db_path)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO route_history (
                created_at, slotting_strategy, path_algorithm, routing_strategy,
                order_size, total_weight_kg, cart_capacity_kg, num_trips,
                distance_m, elapsed_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                slotting_strategy,
                path_algorithm,
                routing_strategy,
                order_size,
                round(total_weight_kg, 2),
                cart_capacity_kg,
                num_trips,
                round(distance_m, 2),
                round(elapsed_ms, 2),
            ),
        )
        conn.commit()


def load_history(limit: int = 50, db_path: str = DB_PATH) -> pd.DataFrame:
    """Завантажує останні записи історії розрахунків у вигляді DataFrame."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            f"""
            SELECT
                id AS "ID",
                created_at AS "Дата та час",
                slotting_strategy AS "Розміщення",
                path_algorithm AS "Пошук шляху",
                routing_strategy AS "Стратегія",
                order_size AS "Позицій",
                total_weight_kg AS "Вага (кг)",
                cart_capacity_kg AS "Ліміт візка (кг)",
                num_trips AS "Рейсів",
                distance_m AS "Довжина (м)",
                elapsed_ms AS "Час (мс)"
            FROM route_history
            ORDER BY id DESC
            LIMIT {int(limit)}
            """,
            conn,
        )
    return df


def clear_history(db_path: str = DB_PATH) -> None:
    """Очищує таблицю історії розрахунків."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM route_history")
        conn.commit()


def parse_order_csv(file_obj, valid_slots: set) -> Tuple[List[str], List[str]]:
    """
    Зчитує замовлення з CSV-файлу (очікується колонка 'slot_id' або перша колонка).
    Повертає: (список валідних комірок, список невідомих комірок).
    """
    df = pd.read_csv(file_obj)
    if df.empty:
        return [], []

    col = "slot_id" if "slot_id" in df.columns else df.columns[0]
    raw_slots = [str(val).strip() for val in df[col].dropna().tolist()]

    valid: List[str] = []
    invalid: List[str] = []
    for sid in raw_slots:
        if sid in valid_slots:
            if sid not in valid:
                valid.append(sid)
        else:
            invalid.append(sid)

    return valid, invalid


if __name__ == "__main__":
    init_db()
    save_calculation(
        slotting_strategy="abc_optimized",
        path_algorithm="astar",
        routing_strategy="aco",
        order_size=18,
        total_weight_kg=159.3,
        cart_capacity_kg=80.0,
        num_trips=3,
        distance_m=120.0,
        elapsed_ms=87.82,
    )
    print("Перевірка SQLite бази даних:")
    print(load_history(limit=5).to_string(index=False))