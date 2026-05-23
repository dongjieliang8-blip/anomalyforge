"""
AnomalyForge — 多Agent协作异常检测流水线

Collector → Profiler → Detector → Alerter
"""

import json
import sys
from pathlib import Path

from .collector import CollectorAgent
from .profiler import ProfilerAgent
from .detector import DetectorAgent
from .alerter import AlerterAgent


class AnomalyForgePipeline:
    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.collector = CollectorAgent(self.config)
        self.profiler = ProfilerAgent()
        self.detector = DetectorAgent(self.config)
        self.alerter = AlerterAgent(self.config)

    def run(self, project_path: str) -> dict:
        print("=" * 60)
        print("AnomalyForge — 多Agent异常检测流水线")
        print("=" * 60)

        # Step 1: 数据采集
        print("\n[1/4] Collector Agent: 采集时序指标数据...")
        df = self.collector.collect(project_path)
        print(f"  采集完成: {len(df)} 行 x {len(df.columns)} 列")

        # Step 2: 行为画像
        print("\n[2/4] Profiler Agent: 构建指标基线画像...")
        profiles = self.profiler.build_profiles(df, project_path)

        # Step 3: 异常检测
        print("\n[3/4] Detector Agent: 多维度异常检测...")
        anomalies = self.detector.detect(df, profiles, project_path)

        # Step 4: 告警推送
        print("\n[4/4] Alerter Agent: 生成告警并推送...")
        alerts = self.alerter.alert(anomalies, project_path)

        # 输出汇总报告
        report = {
            "data_rows": len(df),
            "metrics": [c for c in df.columns if c != "timestamp"],
            "profiles": {k: {"mean": v["mean"], "std": v["std"]} for k, v in profiles.items()},
            "anomaly_count": len(anomalies),
            "alert_count": len(alerts),
            "severity_breakdown": {
                sev: sum(1 for a in alerts if a.severity == sev)
                for sev in ["critical", "warning", "info"]
            },
        }

        output_path = Path(project_path) / "output" / "report.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print("\n" + "=" * 60)
        print(f"流水线完成! 报告已保存至: {output_path}")
        print(f"  总异常: {len(anomalies)}, 总告警: {len(alerts)}")
        print("=" * 60)

        return report


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "run":
        print("用法: python -m src.main run <project_path>")
        sys.exit(1)

    project_path = sys.argv[2]
    pipeline = AnomalyForgePipeline()
    pipeline.run(project_path)


if __name__ == "__main__":
    main()
