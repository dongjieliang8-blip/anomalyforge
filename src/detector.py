"""Detector Agent: 基于统计 + AI 的多维度异常检测"""

import json
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass
class Anomaly:
    timestamp: str
    metric: str
    value: float
    score: float  # 0-1 异常严重度
    method: str   # 检测方法
    details: str = ""


class DetectorAgent:
    """对时序数据执行多策略异常检测，输出统一的 Anomaly 列表。"""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}

    def detect(
        self,
        df: pd.DataFrame,
        profiles: dict[str, dict],
        project_path: str,
    ) -> list[Anomaly]:
        """对每个指标列运行全部检测器，合并去重后返回异常列表。"""
        value_cols = [c for c in df.columns if c != "timestamp"]
        all_anomalies: list[Anomaly] = []

        for col in value_cols:
            series = df[["timestamp", col]].dropna().copy()
            series[col] = series[col].astype(float)
            profile = profiles.get(col, {})

            anomalies = []
            anomalies.extend(self._zscore_detect(series, col, profile))
            anomalies.extend(self._iqr_detect(series, col, profile))
            anomalies.extend(self._isolation_forest_detect(series, col))

            # LLM 异常判断（可选）
            if self.config.get("enable_llm_detection"):
                anomalies.extend(self._llm_detect(series, col, profile))

            all_anomalies.extend(anomalies)
            print(f"  [{col}] 检出异常: {len(anomalies)} 个")

        # 去重: 同一 timestamp + metric 取最高 score
        all_anomalies = self._deduplicate(all_anomalies)

        # 持久化
        out_path = Path(project_path) / "output" / "anomalies.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([asdict(a) for a in all_anomalies], f, ensure_ascii=False, indent=2)

        print(f"  总异常数（去重后）: {len(all_anomalies)}")
        return all_anomalies

    # ------------------------------------------------------------------
    # Z-Score 检测
    # ------------------------------------------------------------------

    def _zscore_detect(self, series: pd.DataFrame, col: str, profile: dict) -> list[Anomaly]:
        mean = profile.get("mean", series[col].mean())
        std = profile.get("std", series[col].std())
        if std == 0:
            return []

        threshold = self.config.get("zscore_threshold", 3.0)
        zscores = (series[col] - mean) / std
        mask = zscores.abs() > threshold

        anomalies = []
        for idx in series.index[mask]:
            z = float(zscores.loc[idx])
            severity = min(abs(z) / 5.0, 1.0)
            anomalies.append(Anomaly(
                timestamp=str(series.loc[idx, "timestamp"]),
                metric=col,
                value=float(series.loc[idx, col]),
                score=round(severity, 4),
                method="zscore",
                details=f"z-score={z:.2f}, threshold={threshold}",
            ))
        return anomalies

    # ------------------------------------------------------------------
    # IQR 检测
    # ------------------------------------------------------------------

    def _iqr_detect(self, series: pd.DataFrame, col: str, profile: dict) -> list[Anomaly]:
        upper = profile.get("iqr_upper", series[col].quantile(0.75) + 1.5 * series[col].quantile(0.75) - series[col].quantile(0.25))
        lower = profile.get("iqr_lower", series[col].quantile(0.25) - 1.5 * (series[col].quantile(0.75) - series[col].quantile(0.25)))

        mask = (series[col] > upper) | (series[col] < lower)
        anomalies = []
        for idx in series.index[mask]:
            val = float(series.loc[idx, col])
            dist = max(abs(val - upper), abs(val - lower))
            iqr = profile.get("iqr", 1)
            severity = min(dist / (iqr + 1e-9), 1.0)
            anomalies.append(Anomaly(
                timestamp=str(series.loc[idx, "timestamp"]),
                metric=col,
                value=val,
                score=round(severity, 4),
                method="iqr",
                details=f"upper={upper:.2f}, lower={lower:.2f}",
            ))
        return anomalies

    # ------------------------------------------------------------------
    # Isolation Forest 检测
    # ------------------------------------------------------------------

    def _isolation_forest_detect(self, series: pd.DataFrame, col: str) -> list[Anomaly]:
        values = series[col].values.reshape(-1, 1)
        if len(values) < 10:
            return []

        contamination = self.config.get("contamination", 0.05)
        model = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
        preds = model.fit_predict(values)
        scores = model.decision_function(values)

        anomalies = []
        for i, (pred, score) in enumerate(zip(preds, scores)):
            if pred == -1:
                idx = series.index[i]
                severity = min(max(0, 0.5 - float(score)), 1.0)
                anomalies.append(Anomaly(
                    timestamp=str(series.loc[idx, "timestamp"]),
                    metric=col,
                    value=float(series.loc[idx, col]),
                    score=round(severity, 4),
                    method="isolation_forest",
                    details=f"raw_score={float(score):.4f}",
                ))
        return anomalies

    # ------------------------------------------------------------------
    # LLM 异常判断（可选，调用 Claude / DeepSeek）
    # ------------------------------------------------------------------

    def _llm_detect(self, series: pd.DataFrame, col: str, profile: dict) -> list[Anomaly]:
        """将最近 N 个数据点发给 LLM，判断是否存在异常。"""
        window = self.config.get("llm_window", 30)
        recent = series.tail(window)
        prompt = (
            f"以下是一段时序指标 `{col}` 的最近 {window} 个采样点:\n"
            f"{recent.to_string(index=False)}\n"
            f"基线画像: mean={profile.get('mean', 'N/A')}, std={profile.get('std', 'N/A')}\n"
            f"请判断是否存在异常点，以 JSON 数组返回，格式: "
            f'[{{"timestamp": "...", "value": N, "reason": "..."}}]。'
            f"如无异常返回空数组 []。只返回 JSON，不要其他内容。"
        )

        try:
            provider = self.config.get("llm_provider", "anthropic")
            api_key = self.config.get("api_key", "")

            if provider == "anthropic":
                import anthropic
                client = anthropic.Anthropic(api_key=api_key)
                msg = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = msg.content[0].text
            else:
                import openai
                client = openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
                resp = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1024,
                )
                text = resp.choices[0].message.content

            # 提取 JSON
            import re
            match = re.search(r'\[.*\]', text, re.DOTALL)
            if not match:
                return []
            items = json.loads(match.group())
            anomalies = []
            for item in items:
                anomalies.append(Anomaly(
                    timestamp=item.get("timestamp", ""),
                    metric=col,
                    value=float(item.get("value", 0)),
                    score=0.8,
                    method="llm",
                    details=item.get("reason", ""),
                ))
            return anomalies

        except Exception as e:
            print(f"  [LLM 检测失败] {e}")
            return []

    # ------------------------------------------------------------------
    # 去重
    # ------------------------------------------------------------------

    @staticmethod
    def _deduplicate(anomalies: list[Anomaly]) -> list[Anomaly]:
        seen: dict[str, Anomaly] = {}
        for a in anomalies:
            key = f"{a.timestamp}|{a.metric}"
            if key not in seen or a.score > seen[key].score:
                seen[key] = a
        result = sorted(seen.values(), key=lambda x: (-x.score, x.timestamp))
        return result
