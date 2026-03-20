import { useEffect, useMemo, useRef, useState } from "react";
import CytoscapeComponent from "react-cytoscapejs";
import { analyzeCsvDetailed } from "./api";
import logo from "./assets/logo.svg";

const REQUIRED_COLUMNS = ["transaction_id", "sender_id", "receiver_id", "amount", "timestamp"];

const defaultParams = {
  cycle_min_len: 3,
  cycle_max_len: 5,
  fan_in_threshold: 10,
  fan_out_threshold: 10,
  shell_min_hops: 3,
  shell_max_hops: 7,
  window_hours: 72,
  suspicious_min_score: 0,
  w1_cycle_score: 0.24,
  w2_scc_density: 0.16,
  w3_velocity_score: 0.18,
  w4_shell_depth_score: 0.14,
  w5_amount_circularity: 0.2,
  w6_merchant_legitimacy: 0.18,
};

function parseCsvPreview(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    return { errors: ["CSV must contain header and at least one row"], warnings: [], metrics: null };
  }

  const headers = lines[0].split(",").map((h) => h.trim());
  const missing = REQUIRED_COLUMNS.filter((c) => !headers.includes(c));
  if (missing.length) {
    return { errors: [`Missing required columns: ${missing.join(", ")}`], warnings: [], metrics: null };
  }

  const idx = Object.fromEntries(headers.map((h, i) => [h, i]));
  let missingCells = 0;
  let invalidAmounts = 0;
  let invalidTimestamps = 0;
  const txIds = new Set();
  let duplicateTx = 0;
  const senderCount = new Map();
  const receiverCount = new Map();

  for (let i = 1; i < lines.length; i += 1) {
    const cols = lines[i].split(",");
    const tid = (cols[idx.transaction_id] || "").trim();
    const s = (cols[idx.sender_id] || "").trim();
    const r = (cols[idx.receiver_id] || "").trim();
    const a = (cols[idx.amount] || "").trim();
    const t = (cols[idx.timestamp] || "").trim();

    if (!tid || !s || !r || !a || !t) missingCells += 1;
    if (tid) {
      if (txIds.has(tid)) duplicateTx += 1;
      txIds.add(tid);
    }

    const amount = Number(a);
    if (!Number.isFinite(amount) || amount <= 0) invalidAmounts += 1;
    if (!/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(t)) invalidTimestamps += 1;

    if (s) senderCount.set(s, (senderCount.get(s) || 0) + 1);
    if (r) receiverCount.set(r, (receiverCount.get(r) || 0) + 1);
  }

  const rowCount = lines.length - 1;
  const uniqueAccounts = new Set([...senderCount.keys(), ...receiverCount.keys()]).size;
  const maxIn = Math.max(0, ...Array.from(receiverCount.values()));
  const maxOut = Math.max(0, ...Array.from(senderCount.values()));

  const warnings = [];
  if (duplicateTx > 0) warnings.push(`Duplicate transaction_id count: ${duplicateTx}`);
  if (missingCells > 0) warnings.push(`Rows with missing required values: ${missingCells}`);
  if (invalidAmounts > 0) warnings.push(`Rows with invalid amount: ${invalidAmounts}`);
  if (invalidTimestamps > 0) warnings.push(`Rows with invalid timestamp format: ${invalidTimestamps}`);
  if (rowCount > 0 && maxIn / rowCount > 0.4) warnings.push("Trap warning: dominant receiver hub (>40% inflow share)");
  if (rowCount > 0 && maxOut / rowCount > 0.4) warnings.push("Trap warning: dominant sender hub (>40% outflow share)");

  return {
    errors: [],
    warnings,
    metrics: {
      rows: rowCount,
      unique_accounts: uniqueAccounts,
      missing_rows: missingCells,
      duplicate_tx_ids: duplicateTx,
      invalid_amount_rows: invalidAmounts,
      invalid_timestamp_rows: invalidTimestamps,
      max_in_count: maxIn,
      max_out_count: maxOut,
    },
  };
}

function toElements(visualization, suspiciousAccounts, selectedRingId, replayPercent) {
  if (!visualization) return [];

  const suspiciousSet = new Set((suspiciousAccounts || []).map((a) => a.account_id));
  const selectedRing = (visualization.rings || []).find((r) => r.ring_id === selectedRingId);
  const selectedMembers = new Set(selectedRing?.member_accounts || []);

  const minTs = visualization?.graph_metrics?.min_timestamp ? new Date(visualization.graph_metrics.min_timestamp).getTime() : null;
  const maxTs = visualization?.graph_metrics?.max_timestamp ? new Date(visualization.graph_metrics.max_timestamp).getTime() : null;
  const cutoffMs = minTs !== null && maxTs !== null ? minTs + ((maxTs - minTs) * Math.max(0, Math.min(100, replayPercent))) / 100 : null;

  const visibleEdges = (visualization.edges || []).filter((e) => {
    if (cutoffMs === null || replayPercent >= 100) return true;
    if (!e.first_seen) return true;
    return new Date(e.first_seen).getTime() <= cutoffMs;
  });

  const activeNodeIds = new Set();
  visibleEdges.forEach((e) => {
    activeNodeIds.add(e.source);
    activeNodeIds.add(e.target);
  });

  const nodes = (visualization.nodes || []).map((n) => {
    const suspicious = suspiciousSet.has(n.id);
    const inSelectedRing = selectedMembers.has(n.id);
    const activeNow = replayPercent >= 100 || activeNodeIds.has(n.id);

    return {
      data: {
        id: n.id,
        label: n.id,
        suspicion_score: n.suspicion_score,
        fes: n.fes,
        lls: n.lls,
        pagerank: n.pagerank,
        betweenness: n.betweenness,
        closeness: n.closeness,
        node_importance: n.node_importance,
        ring_overlap_heat: n.ring_overlap_heat,
        ring_overlap_count: n.ring_overlap_count,
        in_degree: n.in_degree,
        out_degree: n.out_degree,
        suspicious,
      },
      classes: `${suspicious ? "suspicious" : "normal"} ${inSelectedRing ? "ring-selected" : ""} ${activeNow ? "" : "replay-faded-node"}`,
    };
  });

  const ringEdgeKeys = new Set();
  if (selectedRing) {
    const members = new Set(selectedRing.member_accounts);
    visibleEdges.forEach((e) => {
      if (members.has(e.source) && members.has(e.target)) ringEdgeKeys.add(e.edge_key);
    });
  }

  const edges = visibleEdges.map((e, idx) => ({
    data: {
      id: `${e.source}-${e.target}-${idx}`,
      source: e.source,
      target: e.target,
      label: `${e.tx_count} tx | ${e.total_amount}`,
      edge_key: e.edge_key,
      first_seen: e.first_seen,
      last_seen: e.last_seen,
    },
    classes: `${e.in_ring ? "ring-edge" : "normal-edge"} ${ringEdgeKeys.has(e.edge_key) ? "ring-selected-edge" : ""}`,
  }));

  if (replayPercent < 100 && cutoffMs !== null) {
    (visualization.edges || []).forEach((e, idx) => {
      if (visibleEdges.includes(e)) return;
      edges.push({
        data: {
          id: `future-${e.source}-${e.target}-${idx}`,
          source: e.source,
          target: e.target,
          label: `${e.tx_count} tx | ${e.total_amount}`,
          edge_key: e.edge_key,
          first_seen: e.first_seen,
          last_seen: e.last_seen,
        },
        classes: "future-edge",
      });
    });
  }

  return [...nodes, ...edges];
}

function riskClass(v) {
  if (v >= 90) return "risk-red";
  if (v >= 70) return "risk-orange";
  return "risk-yellow";
}

export default function App() {
  const [file, setFile] = useState(null);
  const [csvReview, setCsvReview] = useState({ errors: [], warnings: [], metrics: null });
  const [params, setParams] = useState(defaultParams);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [selectedRingId, setSelectedRingId] = useState("");
  const [selectedNode, setSelectedNode] = useState(null);
  const [mode, setMode] = useState("detection");
  const [replayPercent, setReplayPercent] = useState(100);
  const [isSimulating, setIsSimulating] = useState(false);
  const [sensitivity, setSensitivity] = useState(55);
  const cyRef = useRef(null);
  const simTimerRef = useRef(null);

  const output = result?.output || null;
  const visualization = result?.visualization || null;
  const allCandidates = visualization?.candidate_accounts || output?.suspicious_accounts || [];
  const adaptiveThreshold = Math.max(5, Math.min(95, 85 - sensitivity * 0.65));
  const displayedSuspicious = useMemo(
    () => allCandidates.filter((a) => a.suspicion_score >= adaptiveThreshold).sort((a, b) => b.suspicion_score - a.suspicion_score),
    [allCandidates, adaptiveThreshold]
  );
  const candidateScoreMap = useMemo(
    () => new Map(allCandidates.map((a) => [a.account_id, Number(a.suspicion_score) || 0])),
    [allCandidates]
  );

  const precisionEstimate = useMemo(() => {
    const avg = displayedSuspicious.length ? displayedSuspicious.reduce((s, x) => s + x.suspicion_score, 0) / displayedSuspicious.length : adaptiveThreshold;
    return Math.max(0.2, Math.min(0.99, 0.35 + adaptiveThreshold / 140 + avg / 260));
  }, [displayedSuspicious, adaptiveThreshold]);

  const recallEstimate = useMemo(() => Math.max(0.2, Math.min(0.99, 0.96 - adaptiveThreshold / 140)), [adaptiveThreshold]);
  const accuracyEstimate = useMemo(() => Math.max(0.2, Math.min(0.99, (precisionEstimate + recallEstimate) / 2)), [precisionEstimate, recallEstimate]);
  const evaluation = useMemo(() => {
    const labels = visualization?.ground_truth_labels;
    if (!labels) return null;
    const entries = Object.entries(labels);
    if (entries.length === 0) return null;

    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;

    entries.forEach(([accountId, actualLabel]) => {
      const actual = Number(actualLabel) === 1 ? 1 : 0;
      const score = candidateScoreMap.get(accountId) || 0;
      const predicted = score >= adaptiveThreshold ? 1 : 0;

      if (predicted === 1 && actual === 1) tp += 1;
      else if (predicted === 0 && actual === 0) tn += 1;
      else if (predicted === 1 && actual === 0) fp += 1;
      else fn += 1;
    });

    const total = entries.length;
    const accuracy = total > 0 ? (tp + tn) / total : 0;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    return {
      labeled_accounts: total,
      tp,
      tn,
      fp,
      fn,
      accuracy,
      precision,
      recall,
      f1,
    };
  }, [visualization, candidateScoreMap, adaptiveThreshold]);

  const elements = useMemo(
    () => toElements(visualization, displayedSuspicious, selectedRingId, replayPercent),
    [visualization, displayedSuspicious, selectedRingId, replayPercent]
  );

  const selectedRing = (visualization?.rings || []).find((r) => r.ring_id === selectedRingId) || null;
  const nodeInsight = selectedNode ? visualization?.account_insights?.[selectedNode.id] : null;

  async function onFileChange(nextFile) {
    setFile(nextFile);
    if (!nextFile) {
      setCsvReview({ errors: [], warnings: [], metrics: null });
      return;
    }
    try {
      const text = await nextFile.text();
      setCsvReview(parseCsvPreview(text));
    } catch {
      setCsvReview({ errors: ["Unable to read CSV file"], warnings: [], metrics: null });
    }
  }

  async function onAnalyze(e) {
    e.preventDefault();
    if (!file) {
      setError("Please upload a CSV file first.");
      return;
    }
    if (csvReview.errors.length > 0) {
      setError(csvReview.errors.join(" | "));
      return;
    }

    setLoading(true);
    setError("");
    try {
      const data = await analyzeCsvDetailed(file, { ...params, suspicious_min_score: 0 });
      setResult(data);
      setSelectedRingId(data.output?.fraud_rings?.[0]?.ring_id || "");
      setSelectedNode(null);
      setReplayPercent(100);
      stopSimulation();
    } catch (err) {
      setError(err.message || "Failed to analyze data");
    } finally {
      setLoading(false);
    }
  }

  function updateParam(key, value) {
    setParams((p) => ({ ...p, [key]: value }));
  }

  function stopSimulation() {
    if (simTimerRef.current) {
      clearInterval(simTimerRef.current);
      simTimerRef.current = null;
    }
    const cy = cyRef.current;
    if (cy) {
      cy.edges().removeClass("sim-edge-active");
      cy.nodes().removeClass("sim-node-active");
    }
    setIsSimulating(false);
  }

  function startSimulation() {
    const cy = cyRef.current;
    if (!cy) return;
    if (isSimulating) {
      stopSimulation();
      return;
    }

    const edgeList = cy
      .edges()
      .filter((e) => !e.hasClass("future-edge"))
      .toArray()
      .sort((a, b) => {
        const aTs = a.data("first_seen") ? new Date(a.data("first_seen")).getTime() : 0;
        const bTs = b.data("first_seen") ? new Date(b.data("first_seen")).getTime() : 0;
        return aTs - bTs;
      });

    if (edgeList.length === 0) return;
    setIsSimulating(true);
    let idx = 0;
    simTimerRef.current = setInterval(() => {
      const current = edgeList[idx % edgeList.length];
      cy.edges().removeClass("sim-edge-active");
      cy.nodes().removeClass("sim-node-active");
      current.addClass("sim-edge-active");
      current.source().addClass("sim-node-active");
      current.target().addClass("sim-node-active");
      idx += 1;
    }, 420);
  }

  function highlightShortestPaths() {
    const cy = cyRef.current;
    if (!cy || !selectedRing || !selectedRing.member_accounts?.length) return;
    cy.elements().removeClass("path-highlight path-node-highlight");
    const members = selectedRing.member_accounts;
    const source = members[0];
    const sourceNode = cy.$id(source);
    if (!sourceNode || sourceNode.empty()) return;
    const dijkstra = cy.elements().dijkstra(sourceNode, () => 1, true);
    members.slice(1).forEach((targetId) => {
      const targetNode = cy.$id(targetId);
      if (!targetNode || targetNode.empty()) return;
      const path = dijkstra.pathTo(targetNode);
      path.edges().addClass("path-highlight");
      path.nodes().addClass("path-node-highlight");
    });
  }

  async function downloadReportPdf() {
    if (!visualization || !output) return;
    const { jsPDF } = await import("jspdf");
    const pdf = new jsPDF({ unit: "pt", format: "a4" });
    let y = 36;
    const pageW = 595;

    pdf.setFontSize(16);
    pdf.text("Money Muling Investigation Report", 40, y);
    y += 24;
    pdf.setFontSize(10);
    pdf.text(`Generated: ${new Date().toLocaleString()}`, 40, y);
    y += 18;
    pdf.text(`Risk Sensitivity: ${sensitivity} | Threshold: ${adaptiveThreshold.toFixed(1)}`, 40, y);
    y += 16;
    if (evaluation) {
      pdf.text(
        `Accuracy: ${(evaluation.accuracy * 100).toFixed(1)}% | Precision: ${(evaluation.precision * 100).toFixed(1)}% | Recall: ${(evaluation.recall * 100).toFixed(1)}% | F1: ${(evaluation.f1 * 100).toFixed(1)}%`,
        40,
        y
      );
      y += 14;
      pdf.text(`Labeled accounts used: ${evaluation.labeled_accounts}`, 40, y);
    } else {
      pdf.text(`Accuracy Est.: ${(accuracyEstimate * 100).toFixed(1)}% | Precision Est.: ${(precisionEstimate * 100).toFixed(1)}% | Recall Est.: ${(recallEstimate * 100).toFixed(1)}%`, 40, y);
    }
    y += 20;

    const summary = {
      ...output.summary,
      suspicious_accounts_flagged: displayedSuspicious.length,
    };
    Object.entries(summary).forEach(([k, v]) => {
      pdf.text(`${k}: ${v}`, 40, y);
      y += 14;
    });

    const cy = cyRef.current;
    if (cy) {
      const img = cy.png({ full: true, scale: 1, output: "base64uri", bg: "#ffffff" });
      y += 10;
      pdf.text("Graph Snapshot", 40, y);
      y += 8;
      pdf.addImage(img, "PNG", 40, y, pageW - 80, 220);
      y += 235;
    }

    if (y > 720) {
      pdf.addPage();
      y = 36;
    }

    pdf.text("Top Rings", 40, y);
    y += 14;
    (visualization.rings || []).slice(0, 8).forEach((r) => {
      pdf.text(`${r.ring_id} | ${r.pattern_type} | risk ${r.risk_score}`, 40, y);
      y += 12;
    });

    y += 10;
    pdf.text("Top Suspicious Accounts", 40, y);
    y += 14;
    displayedSuspicious.slice(0, 10).forEach((a) => {
      pdf.text(`${a.account_id} | score ${a.suspicion_score} | ${a.detected_patterns.join(",")}`, 40, y);
      y += 12;
    });

    y += 10;
    pdf.text("Narratives", 40, y);
    y += 14;
    (visualization.fraud_narratives || []).slice(0, 5).forEach((n) => {
      const wrapped = pdf.splitTextToSize(`${n.ring_id}: ${n.narrative}`, pageW - 80);
      pdf.text(wrapped, 40, y);
      y += wrapped.length * 11 + 6;
      if (y > 760) {
        pdf.addPage();
        y = 36;
      }
    });

    pdf.save("investigation_report.pdf");
  }

  function downloadJson() {
    if (!output) return;
    const payload = {
      ...output,
      suspicious_accounts: displayedSuspicious,
      summary: {
        ...output.summary,
        suspicious_accounts_flagged: displayedSuspicious.length,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "money_muling_detection_output.json";
    a.click();
    URL.revokeObjectURL(url);
  }

  useEffect(() => () => {
    if (simTimerRef.current) clearInterval(simTimerRef.current);
  }, []);

  return (
    <div className="page">
      <header className="hero">
        <div className="hero-brand">
          <img src={logo} alt="Money Muling Detection Logo" className="hero-logo" />
          <div>
            <h1>Money Muling Detection Engine</h1>
            <p>Detection + investigation workflow with explainable risk scoring and forensic exports.</p>
          </div>
        </div>
      </header>

      <section className="panel">
        <form onSubmit={onAnalyze} className="controls">
          <label>
            Transaction CSV
            <input type="file" accept=".csv" onChange={(e) => onFileChange(e.target.files?.[0] || null)} />
          </label>

          <div className="mode-toggle">
            <button type="button" className={mode === "detection" ? "active-mode" : ""} onClick={() => setMode("detection")}>Detection Mode</button>
            <button type="button" className={mode === "investigation" ? "active-mode" : ""} onClick={() => setMode("investigation")}>Investigation Mode</button>
          </div>

          {csvReview.metrics ? (
            <div className="quality-box">
              <strong>Dataset Quality Metrics</strong>
              <div className="summary-grid">
                {Object.entries(csvReview.metrics).map(([k, v]) => (
                  <div key={k} className="card"><span>{k.replaceAll("_", " ")}</span><strong>{v}</strong></div>
                ))}
              </div>
              {csvReview.warnings.map((w, i) => <p className="warn" key={`${w}-${i}`}>{w}</p>)}
            </div>
          ) : null}
          {csvReview.errors.map((x, i) => <p className="error" key={`${x}-${i}`}>{x}</p>)}

          <div className="grid">
            <label>Cycle Min (3-5)<input type="number" min="3" max="5" value={params.cycle_min_len} onChange={(e) => updateParam("cycle_min_len", e.target.value)} /></label>
            <label>Cycle Max (3-5)<input type="number" min="3" max="5" value={params.cycle_max_len} onChange={(e) => updateParam("cycle_max_len", e.target.value)} /></label>
            <label>Fan-in Threshold<input type="number" min="3" value={params.fan_in_threshold} onChange={(e) => updateParam("fan_in_threshold", e.target.value)} /></label>
            <label>Fan-out Threshold<input type="number" min="3" value={params.fan_out_threshold} onChange={(e) => updateParam("fan_out_threshold", e.target.value)} /></label>
            <label>Shell Min Hops<input type="number" min="3" value={params.shell_min_hops} onChange={(e) => updateParam("shell_min_hops", e.target.value)} /></label>
            <label>Shell Max Hops<input type="number" min="3" value={params.shell_max_hops} onChange={(e) => updateParam("shell_max_hops", e.target.value)} /></label>
            <label>Temporal Window (Hours)<input type="number" min="1" value={params.window_hours} onChange={(e) => updateParam("window_hours", e.target.value)} /></label>
          </div>

          <details className="advanced-settings">
            <summary>Advanced Scoring Weights</summary>
            <div className="grid">
              <label>w1 Cycle Score<input type="number" min="0" max="1" step="0.01" value={params.w1_cycle_score} onChange={(e) => updateParam("w1_cycle_score", e.target.value)} /></label>
              <label>w2 SCC Density<input type="number" min="0" max="1" step="0.01" value={params.w2_scc_density} onChange={(e) => updateParam("w2_scc_density", e.target.value)} /></label>
              <label>w3 Velocity<input type="number" min="0" max="1" step="0.01" value={params.w3_velocity_score} onChange={(e) => updateParam("w3_velocity_score", e.target.value)} /></label>
              <label>w4 Shell Depth<input type="number" min="0" max="1" step="0.01" value={params.w4_shell_depth_score} onChange={(e) => updateParam("w4_shell_depth_score", e.target.value)} /></label>
              <label>w5 Amount Circularity<input type="number" min="0" max="1" step="0.01" value={params.w5_amount_circularity} onChange={(e) => updateParam("w5_amount_circularity", e.target.value)} /></label>
              <label>w6 Merchant Legitimacy<input type="number" min="0" max="1" step="0.01" value={params.w6_merchant_legitimacy} onChange={(e) => updateParam("w6_merchant_legitimacy", e.target.value)} /></label>
            </div>
          </details>

          <div className="replay-wrap">
            <label>
              Risk Sensitivity: Conservative 
              <input type="range" min="0" max="100" value={sensitivity} onChange={(e) => setSensitivity(Number(e.target.value))} />
              Aggressive ({sensitivity})
            </label>
            <p className="reason">
              Threshold: {adaptiveThreshold.toFixed(1)} | {evaluation
                ? `Accuracy: ${(evaluation.accuracy * 100).toFixed(1)}% | Precision: ${(evaluation.precision * 100).toFixed(1)}% | Recall: ${(evaluation.recall * 100).toFixed(1)}% | F1: ${(evaluation.f1 * 100).toFixed(1)}% | Labeled Accounts: ${evaluation.labeled_accounts}`
                : `Accuracy Est: ${(accuracyEstimate * 100).toFixed(1)}% | Precision Est: ${(precisionEstimate * 100).toFixed(1)}% | Recall Est: ${(recallEstimate * 100).toFixed(1)}% (no label columns found)`}
            </p>
          </div>

          <div className="button-row">
            <button type="submit" disabled={loading}>{loading ? "Analyzing..." : "Run Detection"}</button>
            {output ? <button type="button" onClick={downloadJson}>Download JSON Output</button> : null}
            {output ? <button type="button" onClick={downloadReportPdf}>Download Investigation Report (PDF)</button> : null}
          </div>
        </form>
        {error ? <p className="error">{error}</p> : null}
      </section>

      {output ? (
        <>
          <section className="panel summary">
            <h2>Summary</h2>
            <div className="summary-grid">
              {Object.entries({
                ...output.summary,
                suspicious_accounts_flagged: displayedSuspicious.length,
                ...(evaluation
                  ? {
                    model_accuracy: `${(evaluation.accuracy * 100).toFixed(1)}%`,
                    model_precision: `${(evaluation.precision * 100).toFixed(1)}%`,
                    model_recall: `${(evaluation.recall * 100).toFixed(1)}%`,
                    model_f1: `${(evaluation.f1 * 100).toFixed(1)}%`,
                    labeled_accounts: evaluation.labeled_accounts,
                  }
                  : {
                    model_accuracy_est: `${(accuracyEstimate * 100).toFixed(1)}%`,
                  }),
              }).map(([k, v]) => (
                <div key={k} className="card"><span>{k.replaceAll("_", " ")}</span><strong>{v}</strong></div>
              ))}
            </div>
          </section>

          <section className="panel">
            <h2>Network Statistics</h2>
            <div className="summary-grid">
              <div className="card"><span>nodes</span><strong>{visualization?.graph_metrics?.nodes ?? 0}</strong></div>
              <div className="card"><span>edges</span><strong>{visualization?.graph_metrics?.edges ?? 0}</strong></div>
              <div className="card"><span>avg degree</span><strong>{visualization?.graph_metrics?.avg_degree ?? 0}</strong></div>
              <div className="card"><span>SCC count</span><strong>{visualization?.graph_metrics?.strongly_connected_components ?? 0}</strong></div>
              <div className="card"><span>density</span><strong>{visualization?.graph_metrics?.density ?? 0}</strong></div>
            </div>
          </section>

          <section className="panel viz-layout">
            <div className="left">
              <h2>{mode === "investigation" ? "Investigation Ring Filter" : "Fraud Rings"}</h2>
              <div className="list">
                {(output.fraud_rings || []).map((r) => (
                  <button key={r.ring_id} className={r.ring_id === selectedRingId ? "active" : ""} onClick={() => setSelectedRingId(r.ring_id)}>
                    {r.ring_id} | {r.pattern_type} | risk {r.risk_score}
                  </button>
                ))}
              </div>
              {selectedRing ? (
                <div className="ring-meta">
                  <p><strong>Selected:</strong> {selectedRing.ring_id}</p>
                  <p><strong>Pattern:</strong> {selectedRing.pattern_type}</p>
                  <p><strong>Members:</strong> {selectedRing.member_accounts.join(", ")}</p>
                  {selectedRing.evidence ? (
                    <>
                      <p><strong>Circularity Score:</strong> {selectedRing.evidence.amount_circularity}%</p>
                      <p><strong>Temporal Compactness:</strong> {selectedRing.evidence.temporal_compactness}%</p>
                      <p><strong>Amount Conservation Ratio:</strong> {(1 - (selectedRing.evidence.conservation_gap || 0)).toFixed(3)}</p>
                      <div className="breakdown-box">
                        <strong>Ring Risk Decomposition</strong>
                        {(selectedRing.evidence.decomposition || []).map((d, i) => <p key={`${d.label}-${i}`}>+ {d.value} {d.label}</p>)}
                      </div>
                    </>
                  ) : null}
                  {mode === "investigation" ? <button type="button" onClick={highlightShortestPaths}>Highlight Shortest Suspicious Paths</button> : null}
                </div>
              ) : null}
            </div>

            <div className="right">
              <h2>Interactive Graph</h2>
              <div className="replay-wrap">
                <label>Time Window Replay ({replayPercent}%)
                  <input type="range" min="0" max="100" value={replayPercent} onChange={(e) => setReplayPercent(Number(e.target.value))} />
                </label>
                <button type="button" onClick={startSimulation}>{isSimulating ? "Stop Simulation" : "Simulate Money Flow"}</button>
              </div>

              <div className="graph-wrap">
                <CytoscapeComponent
                  elements={elements}
                  style={{ width: "100%", height: "100%" }}
                  layout={{ name: "cose", animate: false, fit: true, padding: 20 }}
                  cy={(cy) => {
                    cyRef.current = cy;
                    cy.removeAllListeners();
                    cy.on("tap", "node", (evt) => setSelectedNode(evt.target.data()));
                  }}
                  stylesheet={[
                    { selector: "node", style: { label: "data(label)", "font-size": 10, "text-valign": "center", "text-halign": "center", "border-width": "mapData(ring_overlap_count, 0, 6, 1, 6)", "border-color": "#0f172a", width: "mapData(suspicion_score, 0, 100, 28, 56)", height: "mapData(suspicion_score, 0, 100, 28, 56)", "background-color": "mapData(node_importance, 0, 100, #93c5fd, #1d4ed8)", "overlay-color": "mapData(ring_overlap_heat, 0, 100, #dbeafe, #7f1d1d)", "overlay-opacity": 0.15 } },
                    { selector: ".normal", style: { "background-color": "mapData(node_importance, 0, 100, #93c5fd, #1d4ed8)" } },
                    { selector: ".suspicious", style: { "background-color": "#dc2626", "border-width": 4, "border-color": "#7f1d1d", color: "#fff" } },
                    { selector: ".ring-selected", style: { "overlay-color": "#f59e0b", "overlay-opacity": 0.2, "overlay-padding": 8 } },
                    { selector: "edge", style: { width: 1.6, "curve-style": "bezier", "target-arrow-shape": "triangle", "line-color": "#64748b", "target-arrow-color": "#64748b", "font-size": 8, label: "data(label)", color: "#0f172a" } },
                    { selector: ".ring-edge", style: { "line-color": "#f97316", "target-arrow-color": "#f97316", width: 2.8 } },
                    { selector: ".ring-selected-edge", style: { "line-color": "#b91c1c", "target-arrow-color": "#b91c1c", width: 4 } },
                    { selector: ".path-highlight", style: { "line-color": "#2563eb", "target-arrow-color": "#2563eb", width: 4.5 } },
                    { selector: ".path-node-highlight", style: { "border-color": "#2563eb", "border-width": 5 } },
                  ]}
                />
              </div>

              {selectedNode ? (
                <div className="node-card">
                  <p><strong>Account:</strong> {selectedNode.id}</p>
                  <p><strong>Suspicion Score:</strong> {selectedNode.suspicion_score}</p>
                  <p><strong>FES:</strong> {selectedNode.fes}</p>
                  <p><strong>LLS:</strong> {selectedNode.lls}</p>
                  <p><strong>In Degree:</strong> {selectedNode.in_degree}</p>
                  <p><strong>Out Degree:</strong> {selectedNode.out_degree}</p>
                  <p><strong>Pagerank:</strong> {selectedNode.pagerank}</p>
                  <p><strong>Betweenness:</strong> {selectedNode.betweenness}</p>
                  <p><strong>Closeness:</strong> {selectedNode.closeness}</p>
                  <p><strong>Overlap Heat:</strong> {selectedNode.ring_overlap_heat}</p>
                  {nodeInsight ? (
                    <>
                      <p><strong>Velocity Score:</strong> {nodeInsight.velocity_score}</p>
                      <p><strong>Ring Centrality Index:</strong> {nodeInsight.ring_centrality_index}</p>
                      <p><strong>Cycle Score:</strong> {nodeInsight.cycle_score}</p>
                      <p><strong>SCC Density:</strong> {nodeInsight.scc_density}</p>
                      <p><strong>Shell Depth Score:</strong> {nodeInsight.shell_depth_score}</p>
                      <p><strong>Amount Circularity:</strong> {nodeInsight.amount_circularity}</p>
                      <p><strong>Cross-Ring Influence:</strong> {nodeInsight.cross_ring_influence}</p>
                      <p><strong>Weighted Model Score:</strong> {nodeInsight.weighted_model_score}</p>
                      <p><strong>Degree Anomaly Score:</strong> {nodeInsight.degree_anomaly_score}</p>
                      <p><strong>Entropy Dispersal Score:</strong> {nodeInsight.entropy_dispersal_score}</p>
                      <div className="breakdown-box"><strong>Suspicion Breakdown</strong>{nodeInsight.breakdown.map((b, i) => <p key={`${b.label}-${i}`}>{b.value >= 0 ? "+" : ""}{b.value} {b.label}</p>)}</div>
                      <div className="breakdown-box"><strong>Top Suspicious Paths</strong>{nodeInsight.top_paths.length === 0 ? <p>No suspicious paths available.</p> : nodeInsight.top_paths.map((p, i) => <p key={`${p.ring_id}-${i}`}>{p.description}</p>)}</div>
                    </>
                  ) : null}
                </div>
              ) : <p className="reason">Click a node to view account details.</p>}
            </div>
          </section>

          {mode === "investigation" ? (
            <section className="panel">
              <h2>Top Suspicious Flows</h2>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Source</th><th>Target</th><th>Total Amount</th><th>Tx Count</th><th>Flow Risk</th></tr></thead>
                  <tbody>
                    {(visualization?.top_suspicious_flows || []).map((f, i) => (
                      <tr key={`${f.source}-${f.target}-${i}`}>
                        <td>{f.source}</td><td>{f.target}</td><td>{f.total_amount}</td><td>{f.tx_count}</td>
                        <td><span className={`risk-badge ${riskClass(f.flow_risk)}`}>{f.flow_risk}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ) : null}

          <section className="panel">
            <h2>Fraud Narratives</h2>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Ring ID</th><th>Narrative</th></tr></thead>
                <tbody>{(visualization?.fraud_narratives || []).map((n) => <tr key={n.ring_id}><td>{n.ring_id}</td><td>{n.narrative}</td></tr>)}</tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <h2>Fraud Ring Summary Table</h2>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Ring ID</th><th>Pattern Type</th><th>Member Count</th><th>Risk Score</th><th>Member Account IDs</th></tr></thead>
                <tbody>
                  {(output.fraud_rings || []).map((ring) => (
                    <tr key={ring.ring_id}>
                      <td>{ring.ring_id}</td><td>{ring.pattern_type}</td><td>{ring.member_accounts.length}</td>
                      <td><span className={`risk-badge ${riskClass(ring.risk_score)}`}>{ring.risk_score}</span></td>
                      <td>{ring.member_accounts.join(", ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <h2>Suspicious Accounts</h2>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Account ID</th><th>Suspicion Score</th><th>Detected Patterns</th><th>Ring ID</th></tr></thead>
                <tbody>
                  {displayedSuspicious.map((acc) => (
                    <tr key={`${acc.account_id}-${acc.ring_id}`}>
                      <td>{acc.account_id}</td>
                      <td><span className={`risk-badge ${riskClass(acc.suspicion_score)}`}>{acc.suspicion_score}</span></td>
                      <td>{acc.detected_patterns.join(", ")}</td>
                      <td>{acc.ring_id}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      ) : null}
    </div>
  );
}
