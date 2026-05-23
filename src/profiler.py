"""Profiler Agent: 构建指标基线画像，计算统计特征与周期性"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class ProfilerAgent:
    """为每列指标生成基线画像（统计量 + 周期性 + 趋势），供 Detector 使用。"""

    def build_profiles(self, df: pd.DataFrame, project_path: str) -> dict[str, dict[str, Any]]:
        """对所有数值列构建画像，返回 {column: profile_dict}。"""
        value_cols = [c for c in df.columns if c != "timestamp"]
        profiles: dict[str, dict[str, Any]] = {}

        for col in value_cols:
            series = df[col].dropna().astype(float)
            profile = {
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
                "q25": float(series.quantile(0.25)),
                "q75": float(series.quantile(0.75)),
                "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
                "skewness": float(series.skew()),
                "kurtosis": float(series.kurtosis()),
                "cv": float(series.std() / series.mean()) if series.mean() != 0 else 0.0,
                "count": int(len(series)),
            }

            # 趋势检测 — 简单线性回归斜率
            if len(series) > 1:
                x = np.arange(len(series))
                slope, intercept = np.polyfit(x, series.values, 1)
                profile["trend_slope"] = float(slope)
            else:
                profile["trend_slope"] = 0.0

            # 周期性检测 — FFT 主频率
            profile["dominant_period"] = self._detect_period(series.values)

            # 分位数异常阈值
            profile["zscore_upper"] = float(series.mean() + 3 * series.std())
            profile["zscore_lower"] = float(series.mean() - 3 * series.std())
            profile["iqr_upper"] = float(series.quantile(0.75) + 1.5 * (series.quantile(0.75) - series.quantile(0.25)))
            profile["iqr_lower"] = float(series.quantile(0.25) - 1.5 * (series.quantile(0.75) - series.quantile(0.25)))

            profiles[col] = profile
            print(f"  [{col}] mean={profile['mean']:.2f}, std={profile['std']:.2f}, "
                  f"trend={profile['trend_slope']:.4f}, period={profile['dominant_period']}")

        # 持久化
        out_path = Path(project_path) / "output" / "profiles.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(profiles, f, ensure_ascii=False, indent=2)

        return profiles

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_period(values: np.ndarray) -> float | None:
        """通过 FFT 检测主导周期长度（采样点数）。"""
        if len(values) < 10:
            return None
        fft_vals = np.fft.rfft(values - values.mean())
        magnitudes = np.abs(fft_vals)[1:]  # 去掉直流分量
        if len(magnitudes) == 0:
            return None
        peak_idx = int(np.argmax(magnitudes)) + 1
        if peak_idx == 0:
            return None
        period = len(values) / peak_idx
        return round(period, 1)

    @staticmethod
    def ai_enrich(profile: dict, api_key: str = "", provider: str = "anthropic") -> dict:
        """调用 LLM 对画像进行智能解读（可选）。"""
        if not api_key:
            return profile

        prompt = (
            f"以下是某项时序指标的统计画像，请给出简要解读和异常风险评估:\n"
            f"{json.dumps(profile, indent=2, ensure_ascii=False)}"
        )

        try:
            if provider == "anthropic":
                import anthropic
                client = anthropic.Anthropic(api_key=api_key)
                msg = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=512,
                    messages=[{"role": "user", "content": prompt}],
                )
                profile["ai_interpretation"] = msg.content[0].text
            elif provider == "openai":
                import openai
                client = openai.OpenAI(api_key=api_key)
                resp = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=512,
                )
                profile["ai_interpretation"] = resp.choices[0].message.content
        except Exception as e:
            profile["ai_interpretation_error"] = str(e)

        return profile
