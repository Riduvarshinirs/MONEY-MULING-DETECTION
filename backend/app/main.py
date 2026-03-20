from __future__ import annotations

from io import StringIO

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.graph_analysis import AnalysisConfig, analyze_transactions

app = FastAPI(title="Money Muling Detection API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _load_csv_or_raise(raw: bytes) -> pd.DataFrame:
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        text = raw.decode("utf-8")
        return pd.read_csv(StringIO(text))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc


def _run_analysis(df: pd.DataFrame, config: AnalysisConfig) -> dict:
    try:
        return analyze_transactions(df, config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc


def _validate_ranges(cycle_min_len: int, cycle_max_len: int, shell_min_hops: int, shell_max_hops: int) -> None:
    if cycle_min_len > cycle_max_len:
        raise HTTPException(status_code=400, detail="cycle_min_len must be less than or equal to cycle_max_len")
    if shell_min_hops > shell_max_hops:
        raise HTTPException(status_code=400, detail="shell_min_hops must be less than or equal to shell_max_hops")


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    cycle_min_len: int = Query(3, ge=3, le=5),
    cycle_max_len: int = Query(5, ge=3, le=5),
    fan_in_threshold: int = Query(10, ge=3, le=100),
    fan_out_threshold: int = Query(10, ge=3, le=100),
    shell_min_hops: int = Query(3, ge=3, le=8),
    shell_max_hops: int = Query(7, ge=3, le=10),
    window_hours: int = Query(72, ge=1, le=168),
    suspicious_min_score: float = Query(45.0, ge=0.0, le=100.0),
    w1_cycle_score: float = Query(0.24, ge=0.0, le=1.0),
    w2_scc_density: float = Query(0.16, ge=0.0, le=1.0),
    w3_velocity_score: float = Query(0.18, ge=0.0, le=1.0),
    w4_shell_depth_score: float = Query(0.14, ge=0.0, le=1.0),
    w5_amount_circularity: float = Query(0.20, ge=0.0, le=1.0),
    w6_merchant_legitimacy: float = Query(0.18, ge=0.0, le=1.0),
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file")

    raw = await file.read()
    df = _load_csv_or_raise(raw)
    _validate_ranges(cycle_min_len, cycle_max_len, shell_min_hops, shell_max_hops)

    config = AnalysisConfig(
        cycle_min_len=cycle_min_len,
        cycle_max_len=cycle_max_len,
        fan_in_threshold=fan_in_threshold,
        fan_out_threshold=fan_out_threshold,
        shell_min_hops=shell_min_hops,
        shell_max_hops=shell_max_hops,
        window_hours=window_hours,
        suspicious_min_score=suspicious_min_score,
        w1_cycle_score=w1_cycle_score,
        w2_scc_density=w2_scc_density,
        w3_velocity_score=w3_velocity_score,
        w4_shell_depth_score=w4_shell_depth_score,
        w5_amount_circularity=w5_amount_circularity,
        w6_merchant_legitimacy=w6_merchant_legitimacy,
    )
    result = _run_analysis(df, config)
    return result["output"]


@app.post("/analyze-detailed")
async def analyze_detailed(
    file: UploadFile = File(...),
    cycle_min_len: int = Query(3, ge=3, le=5),
    cycle_max_len: int = Query(5, ge=3, le=5),
    fan_in_threshold: int = Query(10, ge=3, le=100),
    fan_out_threshold: int = Query(10, ge=3, le=100),
    shell_min_hops: int = Query(3, ge=3, le=8),
    shell_max_hops: int = Query(7, ge=3, le=10),
    window_hours: int = Query(72, ge=1, le=168),
    suspicious_min_score: float = Query(45.0, ge=0.0, le=100.0),
    w1_cycle_score: float = Query(0.24, ge=0.0, le=1.0),
    w2_scc_density: float = Query(0.16, ge=0.0, le=1.0),
    w3_velocity_score: float = Query(0.18, ge=0.0, le=1.0),
    w4_shell_depth_score: float = Query(0.14, ge=0.0, le=1.0),
    w5_amount_circularity: float = Query(0.20, ge=0.0, le=1.0),
    w6_merchant_legitimacy: float = Query(0.18, ge=0.0, le=1.0),
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file")

    raw = await file.read()
    df = _load_csv_or_raise(raw)
    _validate_ranges(cycle_min_len, cycle_max_len, shell_min_hops, shell_max_hops)

    config = AnalysisConfig(
        cycle_min_len=cycle_min_len,
        cycle_max_len=cycle_max_len,
        fan_in_threshold=fan_in_threshold,
        fan_out_threshold=fan_out_threshold,
        shell_min_hops=shell_min_hops,
        shell_max_hops=shell_max_hops,
        window_hours=window_hours,
        suspicious_min_score=suspicious_min_score,
        w1_cycle_score=w1_cycle_score,
        w2_scc_density=w2_scc_density,
        w3_velocity_score=w3_velocity_score,
        w4_shell_depth_score=w4_shell_depth_score,
        w5_amount_circularity=w5_amount_circularity,
        w6_merchant_legitimacy=w6_merchant_legitimacy,
    )
    return _run_analysis(df, config)
