"""Collector Agent: 采集多源时序指标数据，统一为标准 DataFrame"""

import json
import csv
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


class CollectorAgent:
    """从文件/API/Prometheus 采集时序数据，输出标准化 DataFrame。"""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def collect(self, project_path: str) -> pd.DataFrame:
        """根据配置自动选择数据源并采集。"""
        cfg = self._load_config(project_path)
        source = cfg.get("source", "csv")
        print(f"  数据源类型: {source}")

        if source == "csv":
            return self._collect_csv(project_path, cfg)
        elif source == "prometheus":
            return self._collect_prometheus(cfg)
        elif source == "api":
            return self._collect_api(cfg)
        elif source == "synthetic":
            return self._collect_synthetic(cfg)
        else:
            raise ValueError(f"不支持的数据源类型: {source}")

    # ------------------------------------------------------------------
    # CSV 采集
    # ------------------------------------------------------------------

    def _collect_csv(self, project_path: str, cfg: dict) -> pd.DataFrame:
        csv_file = cfg.get("csv_file", "metrics.csv")
        path = Path(project_path) / csv_file
        df = pd.read_csv(path, parse_dates=[cfg.get("time_column", "timestamp")])
        ts_col = cfg.get("time_column", "timestamp")
        df = df.rename(columns={ts_col: "timestamp"})
        value_cols = cfg.get("value_columns")
        if value_cols:
            df = df[["timestamp"] + value_cols]
        df = df.sort_values("timestamp").reset_index(drop=True)
        print(f"  采集完成: {len(df)} 行, 指标列: {[c for c in df.columns if c != 'timestamp']}")
        return df

    # ------------------------------------------------------------------
    # Prometheus 采集
    # ------------------------------------------------------------------

    def _collect_prometheus(self, cfg: dict) -> pd.DataFrame:
        import requests

        url = cfg.get("prometheus_url", "http://localhost:9090")
        query = cfg.get("prometheus_query", 'up')
        resp = requests.get(f"{url}/api/v1/query_range", params={
            "query": query,
            "start": cfg.get("start", "now-1h"),
            "end": cfg.get("end", "now"),
            "step": cfg.get("step", "60s"),
        }, timeout=30)
        resp.raise_for_status()
        data = resp.json()["data"]["result"]
        if not data:
            return pd.DataFrame(columns=["timestamp"])

        records = []
        for metric in data:
            for ts, val in metric["values"]:
                records.append({"timestamp": pd.to_datetime(ts, unit="s"), "value": float(val)})
        df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
        print(f"  Prometheus 采集: {len(df)} 行")
        return df

    # ------------------------------------------------------------------
    # API 采集
    # ------------------------------------------------------------------

    def _collect_api(self, cfg: dict) -> pd.DataFrame:
        import requests

        url = cfg["api_url"]
        headers = cfg.get("headers", {})
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        records = resp.json()
        df = pd.DataFrame(records)
        ts_col = cfg.get("time_column", "timestamp")
        df["timestamp"] = pd.to_datetime(df[ts_col])
        df = df.sort_values("timestamp").reset_index(drop=True)
        print(f"  API 采集: {len(df)} 行")
        return df

    # ------------------------------------------------------------------
    # 合成数据（Demo / 测试用）
    # ------------------------------------------------------------------

    def _collect_synthetic(self, cfg: dict) -> pd.DataFrame:
        n_points = cfg.get("n_points", 1440)
        metrics = cfg.get("metrics", ["cpu_usage", "memory_usage", "latency_p99"])
        np.random.seed(cfg.get("seed", 42))

        timestamps = pd.date_range("2025-01-01", periods=n_points, freq="1min")
        records = {"timestamp": timestamps}

        for metric in metrics:
            base = np.random.uniform(30, 70)
            trend = np.linspace(0, 10, n_points)
            seasonal = 15 * np.sin(2 * np.pi * np.arange(n_points) / 288)  # 24h 周期 (5min 粒度)
            noise = np.random.normal(0, 3, n_points)
            values = base + trend + seasonal + noise

            # 注入异常点
            n_anomalies = cfg.get("inject_anomalies", 5)
            anomaly_idx = np.random.choice(n_points, n_anomalies, replace=False)
            values[anomaly_idx] *= np.random.uniform(1.8, 3.0, n_anomalies)

            records[metric] = np.clip(values, 0, 100)

        df = pd.DataFrame(records)
        print(f"  合成数据生成: {len(df)} 行, 指标: {metrics}")
        return df

    # ------------------------------------------------------------------
    # 配置加载
    # ------------------------------------------------------------------

    def _load_config(self, project_path: str) -> dict:
        cfg = dict(self.config)
        cfg_path = Path(project_path) / "config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        return cfg
