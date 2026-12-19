"""Interactive view of vendor relationships derived from the local financial ledger."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.database.knowledge_graph import build_vendor_knowledge_graph, graph_to_records
from src.database.load_database import DB_PATH
from src.text_to_sql.schema_inspector import connect_readonly
from src.ui.components import metric_row, page_header


@st.cache_data(ttl=60, show_spinner=False)
def _vendor_options(db_path: str = str(DB_PATH)) -> pd.DataFrame:
    """Read vendor selectors from the existing database through a read-only connection."""
    connection = connect_readonly(Path(db_path))
    try:
        return pd.read_sql_query(
            "SELECT vendor_id, vendor_name, category FROM vendors ORDER BY vendor_name",
            connection,
        )
    finally:
        connection.close()


@st.cache_data(ttl=60, show_spinner=False)
def _graph_records(vendor_id: str, db_path: str = str(DB_PATH)) -> dict[str, list[dict]]:
    """Cache the compact, selected-vendor relationship graph for reruns."""
    return graph_to_records(build_vendor_knowledge_graph(vendor_id, db_path=Path(db_path)))


def render_knowledge_graph() -> None:
    """Render an aggregated, evidence-backed vendor knowledge graph."""
    page_header("Financial knowledge graph",
                "Explore vendor links to categories, transactions, and payment states in the local ledger.")
    st.caption("Nodes and relationships are derived from SQLite records. Transaction totals remain grouped by currency.")
    try:
        vendors = _vendor_options()
    except Exception as exc:
        st.error(f"Vendor relationships could not be loaded ({type(exc).__name__}).")
        return
    if vendors.empty:
        st.info("No vendor records are available to graph.")
        return

    vendor_ids = vendors["vendor_id"].astype(str).tolist()
    selected_id = st.selectbox(
        "Vendor", vendor_ids,
        format_func=lambda value: _vendor_label(vendors, value),
        key="knowledge_graph_vendor",
    )
    try:
        graph = _graph_records(selected_id)
    except Exception as exc:
        st.error(f"The vendor relationship graph could not be built ({type(exc).__name__}).")
        return

    nodes = graph["nodes"]
    edges = graph["edges"]
    metric_row([
        ("Entities and groups", len(nodes), None),
        ("Recorded relationships", len(edges), None),
        ("Vendor category", _vendor_category(vendors, selected_id), None),
    ])
    st.warning("Graph totals describe synthetic records; payment amounts use dataset units. This is a relationship view, not causal analysis.")

    right_nodes = [node for node in nodes if node["kind"] != "vendor"]
    if not right_nodes:
        st.info("This vendor has no linked transaction or payment groups in the current ledger.")
    else:
        figure, axis = plt.subplots(
            figsize=(12, max(5.0, len(right_nodes) * 0.48)), facecolor="#0d1b2b")
        axis.set_facecolor("#0d1b2b")
        axis.set_xlim(-0.15, 1.15)
        axis.set_ylim(-0.1, max(1.0, len(right_nodes) - 0.9))
        axis.axis("off")
        left_y = (len(right_nodes) - 1) / 2
        _draw_node(axis, 0.08, left_y, nodes[0]["label"], "#123b48", "#36c9ae", width=0.32)
        node_by_id = {node["node_id"]: node for node in nodes}
        edge_by_target = {edge["target"]: edge for edge in edges}
        for index, node in enumerate(right_nodes):
            y = len(right_nodes) - index - 1
            edge = edge_by_target[node["node_id"]]
            axis.annotate("", xy=(0.68, y), xytext=(0.27, left_y),
                          arrowprops={"arrowstyle": "->", "color": "#52677c", "lw": 1.1,
                                      "shrinkA": 28, "shrinkB": 34,
                                      "connectionstyle": "arc3,rad=0.0"})
            _draw_node(axis, 0.7, y, node["label"], _node_color(node["kind"]), "#30465b", width=0.48)
            relation = _edge_summary(edge)
            axis.text(0.47, (left_y + y) / 2 + 0.03, relation, color="#a8b8c9",
                      fontsize=7.5, ha="center", va="center", bbox={"facecolor": "#08111f",
                      "edgecolor": "none", "pad": 1.5})
        axis.set_title("Vendor relationship map", color="#edf4fb", fontsize=14, loc="left", pad=12)
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True, use_container_width=True)
        plt.close(figure)

    with st.expander("Graph records"):
        st.markdown("**Entities**")
        st.dataframe(pd.DataFrame(nodes), hide_index=True, use_container_width=True)
        st.markdown("**Relationships and observed totals**")
        st.dataframe(pd.DataFrame(edges), hide_index=True, use_container_width=True)


def _vendor_label(vendors: pd.DataFrame, vendor_id: str) -> str:
    row = vendors.loc[vendors.vendor_id.astype(str) == vendor_id].iloc[0]
    return f"{row['vendor_name']} · {vendor_id} · {row['category']}"


def _vendor_category(vendors: pd.DataFrame, vendor_id: str) -> str:
    return str(vendors.loc[vendors.vendor_id.astype(str) == vendor_id, "category"].iloc[0])


def _node_color(kind: str) -> str:
    if kind == "category":
        return "#26394f"
    if kind == "transaction_group":
        return "#1c3b3a"
    return "#463525"


def _draw_node(axis, x: float, y: float, label: str, face: str, edge: str, *, width: float) -> None:
    axis.text(x, y, label, color="#edf4fb", fontsize=8, ha="center", va="center", wrap=True,
              bbox={"boxstyle": f"round,pad=0.55,rounding_size={width * 2}",
                    "facecolor": face, "edgecolor": edge, "linewidth": 1.0})


def _edge_summary(edge: dict) -> str:
    if edge.get("record_count") is None:
        return edge["relationship"].replace("_", " ").lower()
    amount = f"{edge['total_amount']:,.0f}" if edge.get("total_amount") is not None else "0"
    unit = f" {edge['currency']}" if edge.get("currency") else " units"
    return f"{edge['record_count']} records · {amount}{unit}"
