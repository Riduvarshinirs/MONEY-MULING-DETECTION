from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Any

import networkx as nx
import pandas as pd

EXPECTED_COLUMNS = [
    "transaction_id",
    "sender_id",
    "receiver_id",
    "amount",
    "timestamp",
]

_LABEL_BASE_COLUMNS = [
    "label",
    "is_mule",
    "is_fraud",
    "ground_truth",
    "actual_label",
    "fraud_label",
    "mule_label",
]


@dataclass
class AnalysisConfig:
    cycle_min_len: int = 3
    cycle_max_len: int = 5
    fan_in_threshold: int = 10
    fan_out_threshold: int = 10
    shell_min_hops: int = 3
    shell_max_hops: int = 7
    window_hours: int = 72
    suspicious_min_score: float = 45.0
    w1_cycle_score: float = 0.24
    w2_scc_density: float = 0.16
    w3_velocity_score: float = 0.18
    w4_shell_depth_score: float = 0.14
    w5_amount_circularity: float = 0.20
    w6_merchant_legitimacy: float = 0.18


def _clip(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _edge_key(src: str, dst: str) -> str:
    return f"{src}->{dst}"


def _time_span_hours(ts: list[pd.Timestamp]) -> float:
    if len(ts) < 2:
        return 0.0
    return max(0.0, (max(ts) - min(ts)).total_seconds() / 3600)


def _normalize_weighted_score(raw: float, pos_sum: float, neg_sum: float) -> float:
    min_raw = -(neg_sum * 100.0)
    max_raw = pos_sum * 100.0
    if max_raw <= min_raw:
        return _clip(raw)
    return _clip(((raw - min_raw) / (max_raw - min_raw)) * 100.0)


def _parse_binary_label(value: Any) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        if value == 1:
            return 1
        if value == 0:
            return 0
        return None

    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "fraud", "mule", "suspicious", "positive"}:
        return 1
    if text in {"0", "false", "no", "n", "legit", "normal", "negative"}:
        return 0
    return None


def _extract_ground_truth_labels(tx_raw: pd.DataFrame) -> dict[str, int]:
    votes: dict[str, list[int]] = {}
    if tx_raw.empty:
        return {}

    def _add_vote(account: Any, label_value: Any) -> None:
        account_id = str(account).strip()
        if not account_id:
            return
        label = _parse_binary_label(label_value)
        if label is None:
            return
        votes.setdefault(account_id, []).append(label)

    cols = set(tx_raw.columns)
    sender_cols = [c for c in (f"sender_{x}" for x in _LABEL_BASE_COLUMNS) if c in cols]
    receiver_cols = [c for c in (f"receiver_{x}" for x in _LABEL_BASE_COLUMNS) if c in cols]

    if "sender_id" in cols:
        for label_col in sender_cols:
            for account, label_value in tx_raw[["sender_id", label_col]].itertuples(index=False):
                _add_vote(account, label_value)
    if "receiver_id" in cols:
        for label_col in receiver_cols:
            for account, label_value in tx_raw[["receiver_id", label_col]].itertuples(index=False):
                _add_vote(account, label_value)

    account_cols = [c for c in _LABEL_BASE_COLUMNS if c in cols]
    if "account_id" in cols:
        for label_col in account_cols:
            for account, label_value in tx_raw[["account_id", label_col]].itertuples(index=False):
                _add_vote(account, label_value)

    labels: dict[str, int] = {}
    for account, account_votes in votes.items():
        mean_vote = float(pd.Series(account_votes, dtype="float64").mean())
        labels[account] = 1 if mean_vote >= 0.5 else 0
    return labels


def normalize_transactions(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    tx = df[EXPECTED_COLUMNS].copy()
    tx["transaction_id"] = tx["transaction_id"].astype(str).str.strip()
    tx["sender_id"] = tx["sender_id"].astype(str).str.strip()
    tx["receiver_id"] = tx["receiver_id"].astype(str).str.strip()
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce", utc=True)

    tx = tx.dropna(subset=["transaction_id", "sender_id", "receiver_id", "amount", "timestamp"])
    tx = tx[(tx["sender_id"] != "") & (tx["receiver_id"] != "") & (tx["amount"] > 0)]
    if tx.empty:
        raise ValueError("No valid transactions found after parsing and cleaning")

    return tx.sort_values("timestamp").reset_index(drop=True)


def build_graph(tx: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    for _, row in tx.iterrows():
        src = str(row["sender_id"])
        dst = str(row["receiver_id"])
        amount = float(row["amount"])
        ts = row["timestamp"]

        if graph.has_edge(src, dst):
            edge = graph[src][dst]
            edge["total_amount"] += amount
            edge["tx_count"] += 1
            edge["first_seen"] = min(edge["first_seen"], ts)
            edge["last_seen"] = max(edge["last_seen"], ts)
        else:
            graph.add_edge(src, dst, total_amount=amount, tx_count=1, first_seen=ts, last_seen=ts)

    return graph


def compute_account_stats(tx: pd.DataFrame, graph: nx.DiGraph) -> dict[str, dict[str, Any]]:
    all_accounts = sorted(set(tx["sender_id"]) | set(tx["receiver_id"]))
    sent_count = tx.groupby("sender_id").size().to_dict()
    recv_count = tx.groupby("receiver_id").size().to_dict()

    stats: dict[str, dict[str, Any]] = {}
    for account in all_accounts:
        sent = int(sent_count.get(account, 0))
        recv = int(recv_count.get(account, 0))
        stats[account] = {
            "tx_count": sent + recv,
            "sent_count": sent,
            "recv_count": recv,
            "in_degree": int(graph.in_degree(account)),
            "out_degree": int(graph.out_degree(account)),
        }
    return stats


def _edge_indexes(tx: pd.DataFrame) -> tuple[dict[tuple[str, str], list[pd.Timestamp]], dict[tuple[str, str], list[float]]]:
    edge_times: dict[tuple[str, str], list[pd.Timestamp]] = {}
    edge_amounts: dict[tuple[str, str], list[float]] = {}
    for _, row in tx.iterrows():
        key = (str(row["sender_id"]), str(row["receiver_id"]))
        edge_times.setdefault(key, []).append(row["timestamp"])
        edge_amounts.setdefault(key, []).append(float(row["amount"]))
    for key in edge_times:
        edge_times[key] = sorted(edge_times[key])
    return edge_times, edge_amounts


def _window_best(group: pd.DataFrame, counterpart_col: str, window_hours: int) -> tuple[int, pd.Timestamp, pd.Timestamp]:
    rows = group[["timestamp", counterpart_col]].sort_values("timestamp").reset_index(drop=True)
    left = 0
    counts: dict[str, int] = {}
    best_unique = 0
    best_start = rows.loc[0, "timestamp"]
    best_end = rows.loc[0, "timestamp"]
    w = pd.Timedelta(hours=window_hours)

    for right in range(len(rows)):
        c = str(rows.loc[right, counterpart_col])
        counts[c] = counts.get(c, 0) + 1
        while rows.loc[right, "timestamp"] - rows.loc[left, "timestamp"] > w:
            old = str(rows.loc[left, counterpart_col])
            counts[old] -= 1
            if counts[old] == 0:
                del counts[old]
            left += 1
        unique = len(counts)
        if unique > best_unique:
            best_unique = unique
            best_start = rows.loc[left, "timestamp"]
            best_end = rows.loc[right, "timestamp"]

    return best_unique, best_start, best_end


def detect_cycles(graph: nx.DiGraph, config: AnalysisConfig) -> list[dict[str, Any]]:
    rings: list[dict[str, Any]] = []
    for cycle in nx.simple_cycles(graph):
        c_len = len(cycle)
        if c_len < config.cycle_min_len or c_len > config.cycle_max_len:
            continue
        edges = []
        for i, src in enumerate(cycle):
            dst = cycle[(i + 1) % c_len]
            edges.append((src, dst))
        rings.append(
            {
                "pattern_type": "cycle",
                "detected_pattern": f"cycle_length_{c_len}",
                "member_accounts": sorted(set(cycle)),
                "edge_pairs": edges,
            }
        )
    return rings


def _likely_merchant(account: str, tx: pd.DataFrame, graph: nx.DiGraph) -> bool:
    incoming = tx[tx["receiver_id"] == account]
    if len(incoming) < 15:
        return False
    counterparties = incoming["sender_id"].nunique()
    if counterparties < 12:
        return False
    amt_cv = float((incoming["amount"].std(ddof=0) or 0.0) / max(float(incoming["amount"].mean() or 1.0), 1.0))
    span_days = _time_span_hours(incoming["timestamp"].tolist()) / 24.0
    return graph.out_degree(account) <= 3 and amt_cv < 0.6 and span_days > 10


def _likely_payroll(account: str, tx: pd.DataFrame, graph: nx.DiGraph) -> bool:
    outgoing = tx[tx["sender_id"] == account].sort_values("timestamp")
    if len(outgoing) < 15:
        return False
    recipients = outgoing["receiver_id"].nunique()
    if recipients < 10:
        return False
    mean_amt = float(outgoing["amount"].mean() or 0.0)
    cv = float((outgoing["amount"].std(ddof=0) or 0.0) / mean_amt) if mean_amt > 0 else 1.0
    ts = outgoing["timestamp"].tolist()
    periodicity = 0.0
    if len(ts) > 2:
        gaps = pd.Series([(ts[i + 1] - ts[i]).total_seconds() / 3600 for i in range(len(ts) - 1)])
        periodicity = 1.0 - min(1.0, float((gaps.std(ddof=0) or 0.0) / max(float(gaps.mean() or 1.0), 1.0)))
    return graph.in_degree(account) <= 3 and cv < 0.2 and periodicity > 0.65


def detect_fan_patterns(tx: pd.DataFrame, graph: nx.DiGraph, config: AnalysisConfig) -> list[dict[str, Any]]:
    rings: list[dict[str, Any]] = []

    for receiver, group in tx.groupby("receiver_id"):
        if _likely_merchant(receiver, tx, graph):
            continue
        unique_count, start, end = _window_best(group, "sender_id", config.window_hours)
        if unique_count < config.fan_in_threshold:
            continue
        filtered = group[(group["timestamp"] >= start) & (group["timestamp"] <= end)]
        senders = sorted(set(filtered["sender_id"]))
        edges = [(s, receiver) for s in senders if graph.has_edge(s, receiver)]
        rings.append(
            {
                "pattern_type": "fan_in",
                "detected_pattern": "fan_in_72h",
                "member_accounts": sorted(set(senders + [receiver])),
                "edge_pairs": edges,
            }
        )

    for sender, group in tx.groupby("sender_id"):
        if _likely_payroll(sender, tx, graph):
            continue
        unique_count, start, end = _window_best(group, "receiver_id", config.window_hours)
        if unique_count < config.fan_out_threshold:
            continue
        filtered = group[(group["timestamp"] >= start) & (group["timestamp"] <= end)]
        receivers = sorted(set(filtered["receiver_id"]))
        edges = [(sender, r) for r in receivers if graph.has_edge(sender, r)]
        rings.append(
            {
                "pattern_type": "fan_out",
                "detected_pattern": "fan_out_72h",
                "member_accounts": sorted(set([sender] + receivers)),
                "edge_pairs": edges,
            }
        )

    return rings


def detect_shell_networks(graph: nx.DiGraph, stats: dict[str, dict[str, Any]], config: AnalysisConfig) -> list[dict[str, Any]]:
    rings: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()

    for start in graph.nodes:
        stack = [(start, [start])]
        while stack:
            current, path = stack.pop()
            hops = len(path) - 1
            if hops >= config.shell_min_hops:
                intermediates = path[1:-1]
                if intermediates and all(2 <= stats[n]["tx_count"] <= 3 for n in intermediates):
                    sig = tuple(path)
                    if sig not in seen:
                        seen.add(sig)
                        rings.append(
                            {
                                "pattern_type": "shell_chain",
                                "detected_pattern": "shell_chain_3plus",
                                "member_accounts": sorted(set(path)),
                                "edge_pairs": [(path[i], path[i + 1]) for i in range(len(path) - 1)],
                            }
                        )
            if hops >= config.shell_max_hops:
                continue
            for nxt in graph.successors(current):
                if nxt not in path:
                    stack.append((nxt, path + [nxt]))

    return rings


def detect_scc_clusters(graph: nx.DiGraph) -> list[dict[str, Any]]:
    rings: list[dict[str, Any]] = []
    for comp in nx.strongly_connected_components(graph):
        members = sorted(comp)
        if len(members) < 3:
            continue
        sub = graph.subgraph(members)
        edges = [(u, v) for u, v in sub.edges()]
        if len(edges) < len(members):
            continue
        rings.append(
            {
                "pattern_type": "scc_cluster",
                "detected_pattern": "scc_dense_component",
                "member_accounts": members,
                "edge_pairs": edges,
            }
        )
    return rings


def detect_graph_motifs(graph: nx.DiGraph, limit: int = 40) -> list[dict[str, Any]]:
    rings: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()

    # Triangular flow motifs (3-node directed motif).
    tri_count = 0
    for tri in nx.cycle_basis(graph.to_undirected()):
        if len(tri) != 3:
            continue
        members = sorted(tri)
        edges = [(u, v) for u in members for v in members if u != v and graph.has_edge(u, v)]
        if len(edges) < 3:
            continue
        key = ("motif_triangular_flow", tuple(members), tuple(sorted(_edge_key(s, t) for s, t in edges)))
        if key in seen:
            continue
        seen.add(key)
        rings.append(
            {
                "pattern_type": "motif_triangular_flow",
                "detected_pattern": "motif_triangular_flow",
                "member_accounts": members,
                "edge_pairs": edges,
            }
        )
        tri_count += 1
        if tri_count >= limit:
            break

    # Bi-directional pair motifs.
    pair_count = 0
    for u, v in graph.edges():
        if u >= v:
            continue
        if not graph.has_edge(v, u):
            continue
        members = sorted([u, v])
        edges = [(u, v), (v, u)]
        key = ("motif_bidirectional_pair", tuple(members), tuple(sorted(_edge_key(s, t) for s, t in edges)))
        if key in seen:
            continue
        seen.add(key)
        rings.append(
            {
                "pattern_type": "motif_bidirectional_pair",
                "detected_pattern": "motif_bidirectional_pair",
                "member_accounts": members,
                "edge_pairs": edges,
            }
        )
        pair_count += 1
        if pair_count >= limit:
            break

    # Repeated two-hop bridge motifs.
    bridge_count = 0
    for mid in graph.nodes():
        preds = list(graph.predecessors(mid))
        succs = list(graph.successors(mid))
        if len(preds) < 2 or len(succs) < 2:
            continue
        preds = sorted(preds)[:4]
        succs = sorted(succs)[:4]
        members = sorted(set(preds + [mid] + succs))
        edges = [(p, mid) for p in preds if graph.has_edge(p, mid)] + [(mid, s) for s in succs if graph.has_edge(mid, s)]
        key = ("motif_bridge_account", tuple(members), tuple(sorted(_edge_key(s, t) for s, t in edges)))
        if key in seen:
            continue
        seen.add(key)
        rings.append(
            {
                "pattern_type": "motif_bridge_account",
                "detected_pattern": "motif_bridge_account",
                "member_accounts": members,
                "edge_pairs": edges,
            }
        )
        bridge_count += 1
        if bridge_count >= limit:
            break

    return rings


def _dedupe_rings(rings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    out: list[dict[str, Any]] = []
    for ring in rings:
        members = tuple(sorted(ring["member_accounts"]))
        edges = tuple(sorted(_edge_key(s, t) for s, t in ring["edge_pairs"]))
        key = (ring["pattern_type"], members, edges)
        if key in seen:
            continue
        seen.add(key)
        out.append(ring)
    return out


def _centrality_scores(graph: nx.DiGraph) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    if graph.number_of_nodes() == 0:
        return {}, {}, {}

    try:
        pagerank = nx.pagerank(graph, alpha=0.85)
    except ModuleNotFoundError:
        n = max(1, graph.number_of_nodes())
        pagerank = {node: (graph.in_degree(node) + graph.out_degree(node)) / (2.0 * n) for node in graph.nodes}

    try:
        betweenness = nx.betweenness_centrality(graph, normalized=True)
    except ModuleNotFoundError:
        n = max(1, graph.number_of_nodes())
        betweenness = {node: graph.out_degree(node) / n for node in graph.nodes}

    closeness = nx.closeness_centrality(graph) if graph.number_of_nodes() else {}
    return pagerank, betweenness, closeness


def _burstiness_score(ts: list[pd.Timestamp]) -> float:
    if len(ts) < 3:
        return 0.0
    ordered = sorted(ts)
    gaps = pd.Series([(ordered[i + 1] - ordered[i]).total_seconds() for i in range(len(ordered) - 1)])
    mean_gap = float(gaps.mean() or 0.0)
    if mean_gap <= 0:
        return 100.0
    cv = float((gaps.std(ddof=0) or 0.0) / mean_gap)
    compactness = 1.0 / (1.0 + _time_span_hours(ordered) / 72.0)
    return _clip((cv * 45.0) + (compactness * 55.0))


def _amount_structuring_score(amounts: list[float]) -> float:
    if len(amounts) < 3:
        return 0.0
    s = pd.Series(amounts, dtype="float64")
    mean_amt = float(s.mean() or 0.0)
    if mean_amt <= 0:
        return 0.0
    cv = float((s.std(ddof=0) or 0.0) / mean_amt)
    return _clip((1.0 - min(1.0, cv)) * 100.0)


def _ring_transactions(tx: pd.DataFrame, ring: dict[str, Any]) -> pd.DataFrame:
    edge_keys = set(_edge_key(s, t) for s, t in ring["edge_pairs"])
    keys = (tx["sender_id"].astype(str) + "->" + tx["receiver_id"].astype(str))
    sub = tx[keys.isin(edge_keys)]
    if sub.empty:
        members = set(ring["member_accounts"])
        sub = tx[tx["sender_id"].isin(members) & tx["receiver_id"].isin(members)]
    return sub


def _internal_density_score(graph: nx.DiGraph, members: list[str]) -> float:
    n = len(members)
    if n <= 1:
        return 0.0
    sub = graph.subgraph(members)
    possible = n * (n - 1)
    return _clip((sub.number_of_edges() / max(1, possible)) * 100.0)


def _temporal_compactness_score(ts: list[pd.Timestamp]) -> float:
    span_h = _time_span_hours(ts)
    return _clip(100.0 / (1.0 + span_h / 24.0))


def _amount_circularity_score(sub: pd.DataFrame, members: list[str]) -> tuple[float, float]:
    if sub.empty:
        return 0.0, 0.0

    total_in = float(sub["amount"].sum())
    total_out = float(sub["amount"].sum())
    conservation_gap = abs(total_in - total_out) / max(1.0, total_out)

    in_map = sub.groupby("receiver_id")["amount"].sum().to_dict()
    out_map = sub.groupby("sender_id")["amount"].sum().to_dict()
    diffs = []
    for m in members:
        inc = float(in_map.get(m, 0.0))
        out = float(out_map.get(m, 0.0))
        if max(inc, out) <= 0:
            continue
        diffs.append(abs(inc - out) / max(inc, out))

    mean_diff = float(pd.Series(diffs).mean()) if diffs else 1.0
    circularity = _clip((1.0 - min(1.0, mean_diff)) * 100.0)
    return circularity, conservation_gap


def _bidirectional_reinforcement_score(graph: nx.DiGraph, members: list[str]) -> float:
    if len(members) < 2:
        return 0.0
    pairs = 0
    bi = 0
    mset = set(members)
    for u in members:
        for v in members:
            if u >= v:
                continue
            pairs += 1
            if graph.has_edge(u, v) and graph.has_edge(v, u):
                bi += 1
    if pairs == 0:
        return 0.0
    return _clip((bi / pairs) * 100.0)


def _cycle_recurrence_count(sub: pd.DataFrame) -> int:
    if sub.empty:
        return 0
    return int(sub["timestamp"].dt.date.nunique())


def _ring_cycle_strength(ring: dict[str, Any], graph: nx.DiGraph) -> float:
    p = ring["pattern_type"]
    n = len(ring["member_accounts"])
    if p == "cycle":
        return _clip(80 + (n - 3) * 6)
    if p in {"fan_in", "fan_out"}:
        return _clip(72 + min(18, n))
    if p == "shell_chain":
        return _clip(74 + min(18, n))
    if p == "scc_cluster":
        return _clip(68 + min(22, n * 1.3))
    if p == "motif_triangular_flow":
        return 74.0
    if p == "motif_bidirectional_pair":
        return 62.0
    if p == "motif_bridge_account":
        return 70.0
    return 65.0


def _ring_confidence_score(cycle_strength: float, temporal_compactness: float, amount_circularity: float, internal_density: float) -> float:
    # Requested formula
    return _clip(
        (cycle_strength * 0.30)
        + (temporal_compactness * 0.25)
        + (amount_circularity * 0.25)
        + (internal_density * 0.20)
    )


def _enrich_and_score_rings(
    tx: pd.DataFrame,
    graph: nx.DiGraph,
    rings: list[dict[str, Any]],
    betweenness: dict[str, float],
    closeness: dict[str, float],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    for ring in rings:
        members = ring["member_accounts"]
        sub = _ring_transactions(tx, ring)
        timestamps = sub["timestamp"].tolist()
        amounts = [float(x) for x in sub["amount"].tolist()]

        cycle_strength = _ring_cycle_strength(ring, graph)
        internal_density = _internal_density_score(graph, members)
        temporal_compactness = _temporal_compactness_score(timestamps)
        amount_circularity, conservation_gap = _amount_circularity_score(sub, members)
        bidirectional = _bidirectional_reinforcement_score(graph, members)

        burstiness = _burstiness_score(timestamps)
        amount_structuring = _amount_structuring_score(amounts)

        recurrence_days = _cycle_recurrence_count(sub)
        recurrence_boost = 0.0
        if recurrence_days > 1:
            recurrence_boost = min(15.0, (recurrence_days - 1) * 3.0)

        conservation_boost = 0.0
        if conservation_gap < 0.08:
            conservation_boost = 8.0

        ring_centrality_index = 0.0
        if members:
            vals = [((betweenness.get(m, 0.0) * 100 * 0.6) + (closeness.get(m, 0.0) * 100 * 0.4)) for m in members]
            ring_centrality_index = float(pd.Series(vals).mean()) if vals else 0.0

        confidence = _ring_confidence_score(cycle_strength, temporal_compactness, amount_circularity, internal_density)
        risk_score = _clip(confidence + (bidirectional * 0.10) + (burstiness * 0.08) + (amount_structuring * 0.06) + (ring_centrality_index * 0.08) + recurrence_boost + conservation_boost)
        decomp_struct = round(internal_density * 0.35, 2)
        decomp_temp = round(temporal_compactness * 0.25, 2)
        decomp_circ = round(amount_circularity * 0.20, 2)
        decomp_cross = round(bidirectional * 0.17, 2)

        pattern_name = ring["pattern_type"].replace("_", " ")
        span_h = round(_time_span_hours(timestamps), 2)
        total_amt = round(float(sub["amount"].sum()) if not sub.empty else 0.0, 2)
        narrative = (
            f"A tightly connected {len(members)}-account {pattern_name} pattern was detected within {span_h} hours, "
            f"moving {total_amt} with {round(amount_circularity,1)}% amount circularity and temporal compactness "
            f"{round(temporal_compactness,1)}, indicating potential layering behavior."
        )

        enriched = dict(ring)
        enriched["risk_score"] = round(risk_score, 1)
        enriched["evidence"] = {
            "ring_confidence": round(confidence, 2),
            "cycle_strength": round(cycle_strength, 2),
            "temporal_compactness": round(temporal_compactness, 2),
            "amount_circularity": round(amount_circularity, 2),
            "internal_density": round(internal_density, 2),
            "bidirectional_reinforcement": round(bidirectional, 2),
            "burstiness": round(burstiness, 2),
            "amount_structuring": round(amount_structuring, 2),
            "conservation_gap": round(conservation_gap, 4),
            "recurrence_days": recurrence_days,
            "ring_centrality_index": round(ring_centrality_index, 2),
            "decomposition": [
                {"label": "Structural Density", "value": decomp_struct},
                {"label": "Temporal Compactness", "value": decomp_temp},
                {"label": "Circular Amount Flow", "value": decomp_circ},
                {"label": "Cross-Path Reinforcement", "value": decomp_cross},
            ],
        }
        enriched["narrative"] = narrative
        out.append(enriched)

    return sorted(out, key=lambda x: x["risk_score"], reverse=True)


def _global_velocity_stats(tx: pd.DataFrame) -> tuple[float, float]:
    hourly_counts = tx.set_index("timestamp").resample("1h").size()
    return float(hourly_counts.mean() or 0.0), float(hourly_counts.std(ddof=0) or 0.0)


def _global_degree_stats(graph: nx.DiGraph) -> dict[str, float]:
    in_degrees = pd.Series([graph.in_degree(n) for n in graph.nodes], dtype="float64")
    out_degrees = pd.Series([graph.out_degree(n) for n in graph.nodes], dtype="float64")
    return {
        "in_mean": float(in_degrees.mean() or 0.0),
        "in_std": float(in_degrees.std(ddof=0) or 0.0),
        "out_mean": float(out_degrees.mean() or 0.0),
        "out_std": float(out_degrees.std(ddof=0) or 0.0),
    }


def _degree_anomaly_score(account: str, graph: nx.DiGraph, degree_stats: dict[str, float]) -> float:
    in_deg = float(graph.in_degree(account))
    out_deg = float(graph.out_degree(account))
    in_std = max(degree_stats.get("in_std", 0.0), 0.1)
    out_std = max(degree_stats.get("out_std", 0.0), 0.1)
    zin = (in_deg - degree_stats.get("in_mean", 0.0)) / in_std
    zout = (out_deg - degree_stats.get("out_mean", 0.0)) / out_std
    z = max(zin, zout)
    if z <= 2.0:
        return 0.0
    return _clip((z - 2.0) * 35.0)


def _entropy_dispersal_score(account: str, tx: pd.DataFrame, window_hours: int) -> float:
    outgoing = tx[tx["sender_id"] == account].sort_values("timestamp")
    if len(outgoing) < 4:
        return 0.0

    end_ts = outgoing["timestamp"].max()
    start_ts = end_ts - pd.Timedelta(hours=window_hours)
    window_tx = outgoing[outgoing["timestamp"] >= start_ts]
    if len(window_tx) < 4:
        return 0.0

    recipient_counts = window_tx["receiver_id"].value_counts()
    k = int(recipient_counts.size)
    if k < 3:
        return 0.0

    probs = recipient_counts / recipient_counts.sum()
    entropy = float(-(probs * probs.apply(lambda p: math.log2(max(p, 1e-12)))).sum())
    max_entropy = math.log2(k)
    normalized_entropy = entropy / max(max_entropy, 1e-9)

    span_h = max(1e-6, _time_span_hours(window_tx["timestamp"].tolist()))
    compactness = 1.0 / (1.0 + (span_h / max(window_hours, 1)))
    return _clip((normalized_entropy * 72.0) + (compactness * 28.0))


def _account_velocity_score(account: str, tx: pd.DataFrame, mean_v: float, std_v: float) -> float:
    account_tx = tx[(tx["sender_id"] == account) | (tx["receiver_id"] == account)]
    if account_tx.empty:
        return 0.0
    span_h = max(1.0, _time_span_hours(account_tx["timestamp"].tolist()))
    velocity = len(account_tx) / span_h
    threshold = mean_v + (2.0 * std_v)
    if threshold <= 0:
        return 0.0
    z_like = (velocity - threshold) / max(std_v, 0.1)
    return _clip((z_like + 1.0) * 35.0)


def _merchant_signature(account: str, tx: pd.DataFrame) -> float:
    incoming = tx[tx["receiver_id"] == account]
    if len(incoming) < 8:
        return 0.0
    counterparties = incoming["sender_id"].nunique()
    repetition_ratio = float(len(incoming) / max(counterparties, 1))
    span_h = _time_span_hours(incoming["timestamp"].tolist())
    amt_cv = float((incoming["amount"].std(ddof=0) or 0.0) / max(float(incoming["amount"].mean() or 1.0), 1.0))
    breadth = min(1.0, counterparties / 50.0)
    low_repeat = 1.0 / (1.0 + max(0.0, repetition_ratio - 1.0))
    stable_flow = 1.0 - min(1.0, amt_cv)
    spread = min(1.0, span_h / (24.0 * 20.0))
    return _clip((breadth * 35) + (low_repeat * 20) + (stable_flow * 20) + (spread * 25))


def _payroll_signature(account: str, tx: pd.DataFrame) -> float:
    outgoing = tx[tx["sender_id"] == account].sort_values("timestamp")
    if len(outgoing) < 8:
        return 0.0
    recipients = outgoing["receiver_id"].nunique()
    if recipients < 5:
        return 0.0
    amt_mean = float(outgoing["amount"].mean() or 0.0)
    amt_cv = float((outgoing["amount"].std(ddof=0) or 0.0) / amt_mean) if amt_mean > 0 else 1.0
    ts = outgoing["timestamp"].tolist()
    periodicity = 0.0
    if len(ts) > 2:
        gaps_h = pd.Series([(ts[i + 1] - ts[i]).total_seconds() / 3600 for i in range(len(ts) - 1)])
        periodicity = 1.0 - min(1.0, float((gaps_h.std(ddof=0) or 0.0) / max(float(gaps_h.mean() or 1.0), 1.0)))

    forward_ratio = 0.0
    if recipients > 0:
        recipient_tx = tx[tx["sender_id"].isin(set(outgoing["receiver_id"]))]
        forward_ratio = float(len(recipient_tx) / max(recipients, 1))
    no_forward = 1.0 / (1.0 + forward_ratio)
    return _clip((min(1.0, recipients / 40.0) * 30) + ((1.0 - min(1.0, amt_cv)) * 35) + (periodicity * 20) + (no_forward * 15))


def _legitimate_hub_suppression(account: str, tx: pd.DataFrame, graph: nx.DiGraph, cycle_members: set[str]) -> float:
    if account in cycle_members:
        return 0.0

    deg_high = graph.in_degree(account) >= 20 or graph.out_degree(account) >= 20
    if not deg_high:
        return 0.0

    acct_tx = tx[(tx["sender_id"] == account) | (tx["receiver_id"] == account)].sort_values("timestamp")
    if len(acct_tx) < 15:
        return 0.0

    ts = acct_tx["timestamp"].tolist()
    gaps = pd.Series([(ts[i + 1] - ts[i]).total_seconds() / 3600 for i in range(len(ts) - 1)]) if len(ts) > 1 else pd.Series([0.0])
    interval_consistency = 1.0 - min(1.0, float((gaps.std(ddof=0) or 0.0) / max(float(gaps.mean() or 1.0), 1.0)))

    amt_mean = float(acct_tx["amount"].mean() or 0.0)
    amt_cv = float((acct_tx["amount"].std(ddof=0) or 0.0) / amt_mean) if amt_mean > 0 else 1.0
    amount_stability = 1.0 - min(1.0, amt_cv)

    duration_days = _time_span_hours(ts) / 24.0
    long_history = min(1.0, duration_days / 30.0)

    return _clip((interval_consistency * 35) + (amount_stability * 25) + (long_history * 40))


def _stable_duration_penalty(account: str, tx: pd.DataFrame) -> float:
    acct_tx = tx[(tx["sender_id"] == account) | (tx["receiver_id"] == account)].sort_values("timestamp")
    if len(acct_tx) < 10:
        return 0.0
    span_days = _time_span_hours(acct_tx["timestamp"].tolist()) / 24.0
    if span_days < 20:
        return 0.0
    mean_amt = float(acct_tx["amount"].mean() or 0.0)
    amt_cv = float((acct_tx["amount"].std(ddof=0) or 0.0) / mean_amt) if mean_amt > 0 else 1.0
    ts = acct_tx["timestamp"].tolist()
    if len(ts) > 2:
        gaps = pd.Series([(ts[i + 1] - ts[i]).total_seconds() / 3600 for i in range(len(ts) - 1)])
        interval_cv = float((gaps.std(ddof=0) or 0.0) / max(float(gaps.mean() or 1.0), 1.0))
    else:
        interval_cv = 1.0
    stability = (1.0 - min(1.0, amt_cv)) * 0.5 + (1.0 - min(1.0, interval_cv)) * 0.5
    return _clip(stability * min(100.0, span_days * 2.0))


def _build_suspicious_paths(account: str, rings: list[dict[str, Any]], graph: nx.DiGraph, edge_times: dict[tuple[str, str], list[pd.Timestamp]]) -> list[dict[str, Any]]:
    paths: list[dict[str, Any]] = []
    for ring in rings:
        if account not in ring["member_accounts"]:
            continue
        edges = ring["edge_pairs"]
        if not edges:
            continue

        node_seq = [edges[0][0], edges[0][1]]
        for src, dst in edges[1:]:
            if node_seq[-1] == src:
                node_seq.append(dst)

        ring_amount = 0.0
        ts: list[pd.Timestamp] = []
        for src, dst in edges:
            if graph.has_edge(src, dst):
                ring_amount += float(graph[src][dst].get("total_amount", 0.0))
            vals = edge_times.get((src, dst), [])
            if vals:
                ts.append(vals[0])
                ts.append(vals[-1])

        span_h = round(_time_span_hours(ts), 2)
        paths.append(
            {
                "path": node_seq,
                "description": f"{' -> '.join(node_seq)} | Total moved: {round(ring_amount,2)} in {span_h} hours",
                "ring_id": ring.get("ring_id", ""),
                "risk_score": ring.get("risk_score", 0.0),
            }
        )

    paths = sorted(paths, key=lambda x: x["risk_score"], reverse=True)
    return paths[:5]


def _build_outputs(
    tx: pd.DataFrame,
    graph: nx.DiGraph,
    rings: list[dict[str, Any]],
    edge_times: dict[tuple[str, str], list[pd.Timestamp]],
    processing_time_seconds: float,
    suspicious_min_score: float,
    config: AnalysisConfig,
    ground_truth_labels: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pagerank, betweenness, closeness = _centrality_scores(graph)

    fraud_rings: list[dict[str, Any]] = []
    visualization_rings: list[dict[str, Any]] = []
    account_patterns: dict[str, set[str]] = {}
    account_pattern_types: dict[str, set[str]] = {}
    account_rings: dict[str, list[tuple[str, float]]] = {}
    account_fes: dict[str, list[float]] = {}
    account_ring_evidence: dict[str, list[dict[str, Any]]] = {}
    cycle_members: set[str] = set()
    ring_edge_keys: set[str] = set()

    narratives: list[dict[str, Any]] = []

    for idx, ring in enumerate(rings, start=1):
        ring_id = f"RING_{idx:03d}"
        ring["ring_id"] = ring_id
        if ring["pattern_type"] == "cycle":
            cycle_members.update(ring["member_accounts"])

        fraud_rings.append(
            {
                "ring_id": ring_id,
                "member_accounts": ring["member_accounts"],
                "pattern_type": ring["pattern_type"],
                "risk_score": round(float(ring["risk_score"]), 1),
            }
        )
        visualization_rings.append(
            {
                "ring_id": ring_id,
                "member_accounts": ring["member_accounts"],
                "pattern_type": ring["pattern_type"],
                "risk_score": round(float(ring["risk_score"]), 1),
                "evidence": ring.get("evidence", {}),
                "narrative": ring.get("narrative", ""),
            }
        )

        narratives.append({"ring_id": ring_id, "narrative": ring.get("narrative", "")})

        for src, dst in ring["edge_pairs"]:
            ring_edge_keys.add(_edge_key(src, dst))

        for account in ring["member_accounts"]:
            account_patterns.setdefault(account, set()).add(ring["detected_pattern"])
            account_pattern_types.setdefault(account, set()).add(ring["pattern_type"])
            account_rings.setdefault(account, []).append((ring_id, float(ring["risk_score"])))
            account_fes.setdefault(account, []).append(float(ring.get("evidence", {}).get("ring_confidence", ring["risk_score"])))
            account_ring_evidence.setdefault(account, []).append(
                {
                    "pattern_type": ring["pattern_type"],
                    "member_count": len(ring["member_accounts"]),
                    "risk_score": float(ring["risk_score"]),
                    "evidence": ring.get("evidence", {}),
                }
            )

    mean_v, std_v = _global_velocity_stats(tx)
    degree_stats = _global_degree_stats(graph)
    p95_amount = float(tx["amount"].quantile(0.95) or tx["amount"].max() or 1.0)

    suspicious_accounts: list[dict[str, Any]] = []
    candidate_accounts: list[dict[str, Any]] = []
    account_insights: dict[str, Any] = {}
    lls_map: dict[str, float] = {}
    fes_map: dict[str, float] = {}

    for account, patterns in account_patterns.items():
        memberships = sorted(account_rings[account], key=lambda x: x[1], reverse=True)
        primary_ring_id, top_ring_risk = memberships[0]

        fes = float(pd.Series(account_fes.get(account, [top_ring_risk])).mean())
        velocity_score = _account_velocity_score(account, tx, mean_v, std_v)
        degree_anomaly_score = _degree_anomaly_score(account, graph, degree_stats)
        entropy_score = _entropy_dispersal_score(account, tx, config.window_hours)
        rings_for_account = account_ring_evidence.get(account, [])
        cycle_vals = [r["risk_score"] for r in rings_for_account if r["pattern_type"] == "cycle"]
        scc_vals = [float(r["evidence"].get("internal_density", 0.0)) for r in rings_for_account if r["pattern_type"] == "scc_cluster"]
        shell_vals = [min(100.0, max(0.0, (r["member_count"] - 1) * 20.0)) for r in rings_for_account if r["pattern_type"] == "shell_chain"]
        circular_vals = [float(r["evidence"].get("amount_circularity", 0.0)) for r in rings_for_account]
        cycle_score = float(pd.Series(cycle_vals).mean()) if cycle_vals else 0.0
        scc_density = float(pd.Series(scc_vals).mean()) if scc_vals else 0.0
        shell_depth_score = float(pd.Series(shell_vals).mean()) if shell_vals else 0.0
        amount_circularity = float(pd.Series(circular_vals).mean()) if circular_vals else 0.0

        merchant_ll = _merchant_signature(account, tx)
        payroll_ll = _payroll_signature(account, tx)
        hub_suppression = _legitimate_hub_suppression(account, tx, graph, cycle_members)
        stable_penalty = _stable_duration_penalty(account, tx)
        merchant_legitimacy_score = _clip(max(merchant_ll, payroll_ll, hub_suppression, stable_penalty))

        ring_centrality = _clip((betweenness.get(account, 0.0) * 100 * 0.6) + (closeness.get(account, 0.0) * 100 * 0.4))
        pr_component = pagerank.get(account, 0.0) * 120
        pattern_bonus = len(patterns) * 3.5
        acct_total_amount = float(tx[(tx["sender_id"] == account) | (tx["receiver_id"] == account)]["amount"].sum())
        amount_log_scale = _clip((math.log1p(acct_total_amount) / max(math.log1p(p95_amount), 0.0001)) * 100.0)
        scaled_amount_circularity = _clip(amount_circularity * (0.55 + 0.45 * (amount_log_scale / 100.0)))
        pattern_type_count = len(account_pattern_types.get(account, set()))
        cross_ring_influence = _clip(max(0.0, (pattern_type_count - 1) * 30.0) + max(0.0, (len(memberships) - 1) * 5.0))

        weighted_raw = (
            (config.w1_cycle_score * cycle_score)
            + (config.w2_scc_density * scc_density)
            + (config.w3_velocity_score * velocity_score)
            + (config.w4_shell_depth_score * shell_depth_score)
            + (config.w5_amount_circularity * scaled_amount_circularity)
            - (config.w6_merchant_legitimacy * merchant_legitimacy_score)
        )
        normalized_weighted = _normalize_weighted_score(
            weighted_raw,
            config.w1_cycle_score + config.w2_scc_density + config.w3_velocity_score + config.w4_shell_depth_score + config.w5_amount_circularity,
            config.w6_merchant_legitimacy,
        )
        anomaly_layer = (degree_anomaly_score * 0.10) + (entropy_score * 0.12)
        suspicion_score = _clip((normalized_weighted * 0.74) + (cross_ring_influence * 0.12) + (ring_centrality * 0.05) + min(10.0, pr_component + pattern_bonus) + anomaly_layer)

        if velocity_score >= 60:
            patterns.add("high_velocity")
        if cross_ring_influence >= 40:
            patterns.add("cross_ring_influence")
        if degree_anomaly_score >= 40:
            patterns.add("degree_outlier")
        if entropy_score >= 60:
            patterns.add("high_entropy_dispersal")

        sorted_patterns = sorted(patterns)
        cycle_hit = next((p for p in sorted_patterns if p.startswith("cycle_length_")), "")
        cycle_boost = 30.0 if cycle_hit else 0.0
        velocity_boost = round(velocity_score * 0.15, 2)
        scc_boost = 10.0 if "scc_dense_component" in sorted_patterns else 0.0
        history_reduction = round(-hub_suppression * 0.25, 2) if hub_suppression > 0 else 0.0
        entropy_boost = round(entropy_score * 0.12, 2)
        degree_boost = round(degree_anomaly_score * 0.10, 2)
        model_remainder = round(
            normalized_weighted + entropy_boost + degree_boost - cycle_boost - velocity_boost - scc_boost - history_reduction,
            2,
        )
        breakdown = []
        if cycle_boost:
            breakdown.append({"label": f"Cycle ({cycle_hit.replace('_', ' ')})", "value": round(cycle_boost, 2)})
        if velocity_boost:
            breakdown.append({"label": "High velocity", "value": velocity_boost})
        if scc_boost:
            breakdown.append({"label": "Dense SCC component", "value": round(scc_boost, 2)})
        if history_reduction:
            breakdown.append({"label": "Long activity history", "value": history_reduction})
        if degree_boost:
            breakdown.append({"label": "Global baseline degree anomaly", "value": degree_boost})
        if entropy_boost:
            breakdown.append({"label": "High entropy dispersal", "value": entropy_boost})
        breakdown.append({"label": "Model evidence remainder", "value": model_remainder})

        if suspicion_score >= suspicious_min_score:
            suspicious_accounts.append(
                {
                    "account_id": account,
                    "suspicion_score": round(float(suspicion_score), 1),
                    "detected_patterns": sorted_patterns,
                    "ring_id": primary_ring_id,
                }
            )
        candidate_accounts.append(
            {
                "account_id": account,
                "suspicion_score": round(float(suspicion_score), 1),
                "detected_patterns": sorted_patterns,
                "ring_id": primary_ring_id,
            }
        )

        account_insights[account] = {
            "fes": round(fes, 2),
            "lls": round(merchant_legitimacy_score, 2),
            "velocity_score": round(velocity_score, 2),
            "ring_centrality_index": round(ring_centrality, 2),
            "merchant_signature": round(merchant_ll, 2),
            "payroll_signature": round(payroll_ll, 2),
            "hub_suppression": round(hub_suppression, 2),
            "stable_duration_penalty": round(stable_penalty, 2),
            "cycle_score": round(cycle_score, 2),
            "scc_density": round(scc_density, 2),
            "shell_depth_score": round(shell_depth_score, 2),
            "amount_circularity": round(amount_circularity, 2),
            "amount_log_scale": round(amount_log_scale, 2),
            "cross_ring_influence": round(cross_ring_influence, 2),
            "weighted_model_score": round(normalized_weighted, 2),
            "degree_anomaly_score": round(degree_anomaly_score, 2),
            "entropy_dispersal_score": round(entropy_score, 2),
            "breakdown": breakdown,
            "top_paths": _build_suspicious_paths(account, rings, graph, edge_times),
        }

        lls_map[account] = merchant_legitimacy_score
        fes_map[account] = fes

    suspicious_accounts.sort(key=lambda x: x["suspicion_score"], reverse=True)
    candidate_accounts.sort(key=lambda x: x["suspicion_score"], reverse=True)

    exact_output = {
        "suspicious_accounts": suspicious_accounts,
        "fraud_rings": fraud_rings,
        "summary": {
            "total_accounts_analyzed": int(len(set(tx["sender_id"]) | set(tx["receiver_id"]))),
            "suspicious_accounts_flagged": len(suspicious_accounts),
            "fraud_rings_detected": len(fraud_rings),
            "processing_time_seconds": round(float(processing_time_seconds), 3),
        },
    }

    suspicious_map = {x["account_id"]: x for x in suspicious_accounts}
    candidate_map = {x["account_id"]: x for x in candidate_accounts}
    ring_membership: dict[str, list[float]] = {}
    for r in fraud_rings:
        for m in r["member_accounts"]:
            ring_membership.setdefault(m, []).append(float(r["risk_score"]))
    graph_nodes = [
        {
            "id": node,
            "in_degree": int(graph.in_degree(node)),
            "out_degree": int(graph.out_degree(node)),
            "suspicious": node in suspicious_map,
            "suspicion_score": float(candidate_map.get(node, {}).get("suspicion_score", 0.0)),
            "fes": round(float(fes_map.get(node, 0.0)), 2),
            "lls": round(float(lls_map.get(node, 0.0)), 2),
            "pagerank": round(float(pagerank.get(node, 0.0)), 6),
            "betweenness": round(float(betweenness.get(node, 0.0)), 6),
            "closeness": round(float(closeness.get(node, 0.0)), 6),
            "node_importance": round(_clip((betweenness.get(node, 0.0) * 100 * 0.6) + (closeness.get(node, 0.0) * 100 * 0.4)), 2),
            "ring_overlap_count": int(len(ring_membership.get(node, []))),
            "ring_overlap_heat": round(float(pd.Series(ring_membership.get(node, [0.0])).mean()), 2),
        }
        for node in sorted(graph.nodes)
    ]

    graph_edges = []
    for src, dst, data in graph.edges(data=True):
        key = _edge_key(src, dst)
        graph_edges.append(
            {
                "source": src,
                "target": dst,
                "total_amount": round(float(data.get("total_amount", 0.0)), 2),
                "tx_count": int(data.get("tx_count", 0)),
                "in_ring": key in ring_edge_keys,
                "edge_key": key,
                "first_seen": data.get("first_seen").isoformat() if data.get("first_seen") is not None else None,
                "last_seen": data.get("last_seen").isoformat() if data.get("last_seen") is not None else None,
            }
        )

    top_suspicious_flows = sorted(
        [
            {
                "source": e["source"],
                "target": e["target"],
                "total_amount": e["total_amount"],
                "tx_count": e["tx_count"],
                "in_ring": e["in_ring"],
                "flow_risk": round(min(100.0, (e["total_amount"] / max(1.0, float(tx["amount"].quantile(0.9) or 1.0))) * 30.0 + (e["tx_count"] * 3.0) + (20.0 if e["in_ring"] else 0.0)), 2),
            }
            for e in graph_edges
        ],
        key=lambda x: x["flow_risk"],
        reverse=True,
    )[:25]

    total_nodes = graph.number_of_nodes()
    total_edges = graph.number_of_edges()
    scc_count = nx.number_strongly_connected_components(graph)
    avg_degree = (2.0 * total_edges / total_nodes) if total_nodes > 0 else 0.0
    density = nx.density(graph) if total_nodes > 1 else 0.0
    min_ts = tx["timestamp"].min()
    max_ts = tx["timestamp"].max()

    visualization = {
        "nodes": graph_nodes,
        "edges": graph_edges,
        "rings": visualization_rings,
        "account_insights": account_insights,
        "fraud_narratives": narratives,
        "candidate_accounts": candidate_accounts,
        "ground_truth_labels": ground_truth_labels or {},
        "top_suspicious_flows": top_suspicious_flows,
        "graph_metrics": {
            "nodes": int(total_nodes),
            "edges": int(total_edges),
            "avg_degree": round(float(avg_degree), 3),
            "strongly_connected_components": int(scc_count),
            "density": round(float(density), 6),
            "min_timestamp": min_ts.isoformat() if min_ts is not None else None,
            "max_timestamp": max_ts.isoformat() if max_ts is not None else None,
        },
    }

    return exact_output, visualization


def analyze_transactions(tx_raw: pd.DataFrame, config: AnalysisConfig) -> dict[str, Any]:
    start = perf_counter()

    ground_truth_labels = _extract_ground_truth_labels(tx_raw)
    tx = normalize_transactions(tx_raw)
    graph = build_graph(tx)
    stats = compute_account_stats(tx, graph)
    edge_times, _edge_amounts = _edge_indexes(tx)

    cycle_rings = detect_cycles(graph, config)
    fan_rings = detect_fan_patterns(tx, graph, config)
    shell_rings = detect_shell_networks(graph, stats, config)
    scc_rings = detect_scc_clusters(graph)
    motif_rings = detect_graph_motifs(graph)

    all_rings = _dedupe_rings(cycle_rings + fan_rings + shell_rings + scc_rings + motif_rings)
    _pagerank, betweenness, closeness = _centrality_scores(graph)
    scored = _enrich_and_score_rings(tx, graph, all_rings, betweenness, closeness)

    elapsed = perf_counter() - start
    exact_output, visualization = _build_outputs(
        tx,
        graph,
        scored,
        edge_times,
        elapsed,
        config.suspicious_min_score,
        config,
        ground_truth_labels,
    )
    return {"output": exact_output, "visualization": visualization}
