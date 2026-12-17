"""Read-only, database-backed financial relationship graph for vendor research."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.database.load_database import DB_PATH
from src.text_to_sql.schema_inspector import connect_readonly


@dataclass(frozen=True)
class GraphNode:
    """A financial entity or an aggregate transaction/payment group."""

    node_id: str
    label: str
    kind: str


@dataclass(frozen=True)
class GraphEdge:
    """A relationship with optional observed count and amount evidence."""

    source: str
    target: str
    relationship: str
    record_count: int | None = None
    total_amount: float | None = None
    currency: str | None = None


@dataclass(frozen=True)
class VendorKnowledgeGraph:
    """A read-only subgraph centered on one vendor."""

    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]


def build_vendor_knowledge_graph(vendor_id: str, *, db_path: Path = DB_PATH) -> VendorKnowledgeGraph:
    """Build vendor/category/transaction/payment relationships from SQLite facts.

    Transaction edges are grouped by type, currency, and status so amounts in
    different currencies are never combined. Payment amounts remain in the
    dataset's unspecified units. No LLM, model, or database writes are used.
    """
    connection = connect_readonly(db_path)
    try:
        vendor = connection.execute(
            "SELECT vendor_id, vendor_name, category FROM vendors WHERE vendor_id = ?",
            (vendor_id,),
        ).fetchone()
        if vendor is None:
            raise ValueError("Vendor was not found in the financial database.")

        vendor_node_id = f"vendor:{vendor['vendor_id']}"
        category_node_id = f"category:{vendor['category']}"
        nodes = [
            GraphNode(vendor_node_id, f"{vendor['vendor_name']} ({vendor['vendor_id']})", "vendor"),
            GraphNode(category_node_id, str(vendor["category"]), "category"),
        ]
        edges = [GraphEdge(vendor_node_id, category_node_id, "BELONGS_TO")]

        transaction_groups = connection.execute(
            """SELECT transaction_type, currency, status, COUNT(*) AS record_count,
                      SUM(amount) AS total_amount
               FROM transactions WHERE vendor_id = ?
               GROUP BY transaction_type, currency, status
               ORDER BY transaction_type, currency, status""",
            (vendor_id,),
        ).fetchall()
        for row in transaction_groups:
            node_id = "transaction:" + ":".join(
                str(row[key]) for key in ("transaction_type", "currency", "status")
            )
            label = f"{row['transaction_type']} · {row['currency']} · {row['status']}"
            nodes.append(GraphNode(node_id, label, "transaction_group"))
            edges.append(GraphEdge(
                vendor_node_id, node_id, "HAS_TRANSACTIONS", int(row["record_count"]),
                float(row["total_amount"] or Decimal("0")), str(row["currency"]),
            ))

        payment_groups = connection.execute(
            """SELECT payment_status, COUNT(*) AS record_count, SUM(amount) AS total_amount
               FROM payments WHERE vendor_id = ? GROUP BY payment_status ORDER BY payment_status""",
            (vendor_id,),
        ).fetchall()
        for row in payment_groups:
            node_id = f"payment:{row['payment_status']}"
            nodes.append(GraphNode(node_id, f"Payments · {row['payment_status']}", "payment_group"))
            edges.append(GraphEdge(
                vendor_node_id, node_id, "HAS_PAYMENTS", int(row["record_count"]),
                float(row["total_amount"] or Decimal("0")),
            ))

        return VendorKnowledgeGraph(tuple(nodes), tuple(edges))
    finally:
        connection.close()


def graph_to_records(graph: VendorKnowledgeGraph) -> dict[str, list[dict[str, Any]]]:
    """Convert graph records into UI- and JSON-friendly dictionaries."""
    return {
        "nodes": [{"node_id": n.node_id, "label": n.label, "kind": n.kind} for n in graph.nodes],
        "edges": [{"source": e.source, "target": e.target, "relationship": e.relationship,
                   "record_count": e.record_count, "total_amount": e.total_amount,
                   "currency": e.currency} for e in graph.edges],
    }
