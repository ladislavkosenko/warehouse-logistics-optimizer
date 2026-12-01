import math
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from warehouse_graph import WarehouseGraph
from routing import plan_picking_route
from database import init_db, save_calculation, load_history, clear_history, parse_order_csv
from experiments import (
    STRATEGIES,
    STRATEGY_LABELS,
    run_benchmark,
    compare_pathfinding,
    simulate_slotting_and_heatmap,
)

init_db()

st.set_page_config(
    page_title="Оптимізація складської логістики",
    layout="wide",
)

st.title("Моделювання та оптимізація складської логістики")
st.caption(
    "Графова модель складу, пошук найкоротших шляхів (Дейкстра, A*), "
    "евристики (S-подібний, NN, 2-opt), метаевристика (ACO), CVRP та ABC-слотинг."
)

TRIP_COLORS = ["#2563EB", "#DC2626", "#9333EA", "#059669", "#D97706", "#0891B2"]

# --- Бічна панель ---
with st.sidebar:
    st.header("1. Топологія та розміщення")
    num_aisles = st.slider("Кількість проходів", 3, 10, 6)
    aisle_length = st.slider("Довжина проходу (секцій)", 6, 20, 12)
    step_distance = st.number_input("Крок сітки (м)", 0.5, 5.0, 1.5, 0.5)
    has_middle = st.checkbox("Центральний поперечний прохід", value=True)
    one_way = st.checkbox("Односторонні вертикальні проходи", value=False)
    slotting_strategy = st.selectbox(
        "Розміщення товарів (Slotting)",
        options=["abc_optimized", "random"],
        format_func=lambda s: "Оптимізований ABC-слотинг" if s == "abc_optimized" else "Хаотичне розміщення",
    )

    wh = WarehouseGraph(
        num_aisles=num_aisles,
        aisle_length=aisle_length,
        has_middle_cross_aisle=has_middle,
        step_distance_m=step_distance,
        one_way_aisles=one_way,
        slotting_strategy=slotting_strategy,
    )

    st.header("2. Обмеження (затори / CVRP)")
    aisle_nodes = sorted([n for n, t in wh.node_types.items() if t == "aisle"])
    blocked_selection = st.multiselect(
        "Заблоковані вершини проходів",
        options=aisle_nodes,
        format_func=lambda n: f"({n[0]}, {n[1]})",
    )
    for b_node in blocked_selection:
        wh.block_node(b_node)

    use_capacity = st.checkbox("Обмеження вантажопідйомності (CVRP)", value=True)
    cart_capacity = (
        st.slider("Вантажопідйомність візка (кг)", 30, 300, 100, step=10)
        if use_capacity
        else None
    )

    st.header("3. Замовлення та алгоритми")
    order_source = st.radio("Джерело замовлення", ["Генератор", "Імпорт CSV"])

    if order_source == "Імпорт CSV":
        sample_df = pd.DataFrame({"slot_id": wh.generate_random_order(10, seed=42)})
        st.download_button(
            "Завантажити приклад CSV",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_order.csv",
            mime="text/csv",
        )
        uploaded_file = st.file_uploader("Оберіть CSV-файл замовлення", type=["csv"])
        if uploaded_file is not None:
            valid_slots, invalid_slots = parse_order_csv(
                uploaded_file, set(wh.storage_slots.keys())
            )
            if invalid_slots:
                st.warning(f"Пропущено невідомі комірки: {', '.join(invalid_slots[:5])}")
            order = valid_slots if valid_slots else wh.generate_random_order(10, seed=42)
        else:
            st.info("Файл не завантажено — використано тестове замовлення.")
            order = wh.generate_random_order(10, seed=42)
    else:
        max_items = max(1, min(60, len(wh.storage_slots)))
        order_size = st.slider("Позицій у замовленні", 3, max_items, min(18, max_items))
        use_abc_demand = st.checkbox("Попит за принципом Парето (ABC 80/20)", value=True)
        seed = st.number_input("Seed генератора", 1, 9999, 42)
        order = wh.generate_random_order(
            order_size, seed=int(seed), use_abc_demand=use_abc_demand
        )

    path_algo = st.selectbox(
        "Пошук найкоротшого шляху",
        options=["astar", "dijkstra"],
        format_func=lambda a: "A* (манхеттенська евристика)" if a == "astar" else "Алгоритм Дейкстри",
    )
    selected_strategy = st.selectbox(
        "Стратегія маршрутизації",
        options=STRATEGIES,
        index=4,
        format_func=lambda s: STRATEGY_LABELS[s],
    )
    aco_iters = st.slider("Ітерацій ACO", 15, 100, 45, step=5) if selected_strategy == "aco" else 45
    picker_speed = st.number_input("Швидкість руху (м/с)", 0.5, 3.0, 1.2, 0.1)


def build_warehouse_figure(
    graph: WarehouseGraph, order_slots: list, trips: list, title: str
) -> go.Figure:
    """Будує 2D-карту складу з відображенням ABC-зон та окремих рейсів CVRP."""
    fig = go.Figure()

    # Прохідні вершини
    walk_x = [n[0] for n in graph.adjacency if n not in graph.blocked_nodes]
    walk_y = [n[1] for n in graph.adjacency if n not in graph.blocked_nodes]
    fig.add_trace(
        go.Scatter(
            x=walk_x,
            y=walk_y,
            mode="markers",
            marker=dict(size=6, color="#E2E8F0", symbol="square"),
            name="Проходи",
            hoverinfo="skip",
        )
    )

    # Стелажі з кольоровим кодуванням ABC
    order_set = set(order_slots)
    abc_colors = {"A": "#FCA5A5", "B": "#93C5FD", "C": "#CBD5E1"}
    for cls in ["A", "B", "C"]:
        rx, ry, txt = [], [], []
        for sid, info in graph.storage_slots.items():
            if info["abc_class"] == cls and sid not in order_set:
                rx.append(info["coord"][0])
                ry.append(info["coord"][1])
                txt.append(f"{sid} | Клас {cls} | {info['weight_kg']} кг")
        if rx:
            fig.add_trace(
                go.Scatter(
                    x=rx,
                    y=ry,
                    mode="markers",
                    marker=dict(size=13, color=abc_colors[cls], symbol="square"),
                    text=txt,
                    hovertemplate="%{text}<extra></extra>",
                    name=f"Стелажі (Клас {cls})",
                )
            )

    # Комірки поточного замовлення
    tx, ty, ttxt = [], [], []
    for sid in order_slots:
        if sid in graph.storage_slots:
            info = graph.storage_slots[sid]
            tx.append(info["coord"][0])
            ty.append(info["coord"][1])
            ttxt.append(f"ЗАМОВЛЕННЯ: {sid} | Клас {info['abc_class']} | {info['weight_kg']} кг")
    fig.add_trace(
        go.Scatter(
            x=tx,
            y=ty,
            mode="markers",
            marker=dict(
                size=16,
                color="#F59E0B",
                symbol="square",
                line=dict(color="#78350F", width=2),
            ),
            text=ttxt,
            hovertemplate="%{text}<extra></extra>",
            name="Комірки замовлення",
        )
    )

    # Заблоковані вершини
    if graph.blocked_nodes:
        fig.add_trace(
            go.Scatter(
                x=[n[0] for n in graph.blocked_nodes],
                y=[n[1] for n in graph.blocked_nodes],
                mode="markers",
                marker=dict(size=14, color="#DC2626", symbol="x"),
                name="Заблоковано",
            )
        )

    # Окремі рейси маршруту різними кольорами
    for idx, trip in enumerate(trips):
        fp = trip["full_path"]
        if not fp:
            continue
        color = TRIP_COLORS[idx % len(TRIP_COLORS)]
        # Легке зміщення для візуального розрізнення накладених рейсів
        offset = (idx - (len(trips) - 1) / 2) * 0.08
        fig.add_trace(
            go.Scatter(
                x=[n[0] + offset for n in fp],
                y=[n[1] + offset for n in fp],
                mode="lines+markers",
                line=dict(color=color, width=3),
                marker=dict(size=5, color=color),
                name=f"Рейс №{trip['trip_number']} ({trip['distance_m']} м, {trip['weight_kg']} кг)",
            )
        )

    # Зона відвантаження
    fig.add_trace(
        go.Scatter(
            x=[graph.depot[0]],
            y=[graph.depot[1]],
            mode="markers",
            marker=dict(size=18, color="#16A34A", symbol="star"),
            name="Зона відвантаження (Depot)",
        )
    )

    fig.update_layout(
        title=title,
        xaxis=dict(title="Координата X (ряди)", dtick=1, showgrid=False),
        yaxis=dict(
            title="Координата Y (секції)",
            dtick=1,
            showgrid=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        height=560,
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_heatmap_figure(graph: WarehouseGraph, traffic: dict, title: str) -> go.Figure:
    """Будує 2D теплову карту завантаженості проходів складу."""
    z = [[0 for _ in range(graph.width)] for _ in range(graph.height)]
    for (x, y), count in traffic.items():
        if 0 <= y < graph.height and 0 <= x < graph.width:
            z[y][x] = count

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(range(graph.width)),
            y=list(range(graph.height)),
            colorscale="YlOrRd",
            colorbar=dict(title="К-сть проходів"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis=dict(title="Координата X", dtick=1),
        yaxis=dict(title="Координата Y", dtick=1, scaleanchor="x", scaleratio=1),
        height=460,
    )
    return fig


# --- Вкладки ---
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Карта та Picking List",
        "Порівняння 5 стратегій",
        "ABC-слотинг і Теплова карта",
        "Пакетний експеримент",
        "Історія (SQLite)",
    ]
)

with tab1:
    res = plan_picking_route(
        wh,
        order,
        strategy=selected_strategy,
        path_algorithm=path_algo,
        cart_capacity_kg=cart_capacity,
        aco_iterations=aco_iters,
    )
    base_res = plan_picking_route(
        wh,
        order,
        strategy="order_list",
        path_algorithm=path_algo,
        cart_capacity_kg=cart_capacity,
    )

    if math.isinf(res["distance_m"]):
        st.error("Маршрут неможливо побудувати: деякі комірки недосяжні.")
    else:
        saving = (
            (1.0 - res["distance_m"] / base_res["distance_m"]) * 100.0
            if base_res["distance_m"] > 0
            else 0.0
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Довжина маршруту", f"{res['distance_m']:.1f} м")
        c2.metric("Рейсів (CVRP)", f"{res['num_trips']}")
        c3.metric("Вага замовлення", f"{res['total_weight_kg']} кг")
        c4.metric("Економія vs базовий", f"{saving:.1f} %")
        c5.metric("Час розрахунку", f"{res['elapsed_ms']:.2f} мс")

        if st.button("Зберегти розрахунок в історію (SQLite)"):
            save_calculation(
                slotting_strategy=slotting_strategy,
                path_algorithm=path_algo,
                routing_strategy=selected_strategy,
                order_size=len(order),
                total_weight_kg=res["total_weight_kg"],
                cart_capacity_kg=cart_capacity,
                num_trips=res["num_trips"],
                distance_m=res["distance_m"],
                elapsed_ms=res["elapsed_ms"],
            )
            st.success("Результат збережено в базу даних warehouse_history.db")

        fig = build_warehouse_figure(
            wh,
            order,
            res["trips"],
            title=f"Маршрут: {STRATEGY_LABELS[selected_strategy]} ({len(order)} позицій)",
        )
        st.plotly_chart(fig, use_container_width=True)

        if res["convergence_history"]:
            st.subheader("Графік збіжності мурашиного алгоритму (ACO)")
            conv_df = pd.DataFrame(
                {
                    "Ітерація": range(1, len(res["convergence_history"]) + 1),
                    "Найкраща довжина (м)": res["convergence_history"],
                }
            )
            fig_conv = px.line(
                conv_df,
                x="Ітерація",
                y="Найкраща довжина (м)",
                markers=True,
                title="Динаміка зменшення довжини маршруту по ітераціях ACO",
            )
            st.plotly_chart(fig_conv, use_container_width=True)

        st.subheader("Маршрутний лист комірника (Picking List)")
        pick_df = pd.DataFrame(res["picking_list"])
        st.dataframe(pick_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Завантажити маршрутний лист (CSV)",
            data=pick_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="picking_list.csv",
            mime="text/csv",
        )

with tab2:
    st.subheader("Порівняння 5 стратегій на поточному замовленні")
    comp_rows = []
    for strat in STRATEGIES:
        r = plan_picking_route(
            wh,
            order,
            strategy=strat,
            path_algorithm=path_algo,
            cart_capacity_kg=cart_capacity,
            aco_iterations=aco_iters,
        )
        comp_rows.append(
            {
                "Стратегія": STRATEGY_LABELS[strat],
                "Рейсів": r["num_trips"],
                "Довжина маршруту (м)": round(r["distance_m"], 2),
                "Час руху (с)": round(r["distance_m"] / picker_speed, 1)
                if not math.isinf(r["distance_m"])
                else math.inf,
                "Час розрахунку (мс)": round(r["elapsed_ms"], 2),
                "Відвідано вершин": r["visited_nodes"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig_bar = px.bar(
        comp_df,
        x="Стратегія",
        y="Довжина маршруту (м)",
        color="Стратегія",
        text_auto=".1f",
        title="Порівняння довжини маршруту за стратегіями",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with tab3:
    st.subheader("Аналіз ABC-слотингу та теплова карта завантаженості проходів")
    sim_orders = st.slider("Кількість замовлень у симуляції", 10, 60, 25, step=5)
    sim_size = st.slider("Середній розмір замовлення", 5, 30, 15, step=5)
    if st.button("Запустити симуляцію ABC-слотингу", type="primary"):
        with st.spinner("Моделювання потоку замовлень..."):
            slot_df, traffic_map = simulate_slotting_and_heatmap(
                num_aisles=num_aisles,
                aisle_length=aisle_length,
                has_middle_cross_aisle=has_middle,
                step_distance_m=step_distance,
                one_way_aisles=one_way,
                blocked_nodes=set(blocked_selection),
                num_orders=sim_orders,
                order_size=sim_size,
                routing_strategy="two_opt",
                cart_capacity_kg=cart_capacity,
            )

        st.dataframe(slot_df, use_container_width=True, hide_index=True)

        rand_d = slot_df.loc[0, "Середня довжина маршруту (м)"]
        abc_d = slot_df.loc[1, "Середня довжина маршруту (м)"]
        if rand_d > 0:
            gain = (1.0 - abc_d / rand_d) * 100.0
            st.success(
                f"Оптимізований ABC-слотинг скоротив середній пробіг на **{gain:.1f} %** "
                f"(з {rand_d} м до {abc_d} м)."
            )

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.plotly_chart(
                build_heatmap_figure(
                    wh, traffic_map["random"], "Теплова карта: хаотичне розміщення"
                ),
                use_container_width=True,
            )
        with col_h2:
            st.plotly_chart(
                build_heatmap_figure(
                    wh, traffic_map["abc_optimized"], "Теплова карта: ABC-слотинг"
                ),
                use_container_width=True,
            )

with tab4:
    st.subheader("Пакетний обчислювальний експеримент (для Розділу 4)")
    trials = st.slider("Кількість повторів для кожного розміру", 3, 15, 5)
    if st.button("Запустити пакетний експеримент", type="primary"):
        with st.spinner("Виконуються обчислення (включно з ACO)..."):
            bench_df = run_benchmark(
                wh,
                order_sizes=(5, 15, 30),
                trials=trials,
                path_algorithm=path_algo,
                cart_capacity_kg=cart_capacity,
            )
            pf_df = compare_pathfinding(wh, order_sizes=(5, 15, 30), trials=trials)

        st.markdown("### 1. Порівняння 5 стратегій маршрутизації")
        st.dataframe(bench_df, use_container_width=True, hide_index=True)
        st.plotly_chart(
            px.line(
                bench_df,
                x="Розмір замовлення",
                y="Довжина маршруту (м)",
                color="Стратегія",
                markers=True,
                title="Залежність довжини маршруту від розміру замовлення",
            ),
            use_container_width=True,
        )
        st.download_button(
            "Завантажити таблицю стратегій (CSV)",
            data=bench_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="benchmark_results.csv",
            mime="text/csv",
        )

        st.markdown("### 2. Порівняння Дейкстри та A*")
        st.dataframe(pf_df, use_container_width=True, hide_index=True)
        st.plotly_chart(
            px.bar(
                pf_df,
                x="Розмір замовлення",
                y="Відвідано вершин",
                color="Алгоритм пошуку",
                barmode="group",
                text_auto=".0f",
                title="Кількість відвіданих вершин графа: Дейкстра vs A*",
            ),
            use_container_width=True,
        )
        st.download_button(
            "Завантажити порівняння Дейкстри та A* (CSV)",
            data=pf_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="pathfinding_comparison.csv",
            mime="text/csv",
        )

with tab5:
    st.subheader("Історія розрахунків (SQLite)")
    hist_df = load_history(limit=100)
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
    col_db1, col_db2 = st.columns([1, 4])
    with col_db1:
        st.download_button(
            "Експорт історії (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="warehouse_history.csv",
            mime="text/csv",
        )
    with col_db2:
        if st.button("Очистити історію"):
            clear_history()
            st.rerun()