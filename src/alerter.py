"""Alerter Agent: 评估异常严重等级，生成告警并推送"""

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from .detector import Anomaly


@dataclass
class Alert:
    alert_id: str
    severity: str       # critical / warning / info
    metric: str
    timestamp: str
    value: float
    score: float
    message: str
    method: str
    details: str
    created_at: str


class AlerterAgent:
    """将 Anomaly 列表转化为分级 Alert，支持日志/Webhook/控制台输出。"""

    SEVERITY_THRESHOLDS = {
        "critical": 0.7,
        "warning": 0.4,
        "info": 0.0,
    }

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}

    def alert(
        self,
        anomalies: list[Anomaly],
        project_path: str,
    ) -> list[Alert]:
        """将异常转为告警，输出并可选推送。"""
        alerts: list[Alert] = []
        for i, anomaly in enumerate(anomalies):
            severity = self._classify_severity(anomaly.score)
            alert = Alert(
                alert_id=f"AF-{datetime.now().strftime('%Y%m%d')}-{i+1:04d}",
                severity=severity,
                metric=anomaly.metric,
                timestamp=anomaly.timestamp,
                value=anomaly.value,
                score=anomaly.score,
                message=self._build_message(anomaly, severity),
                method=anomaly.method,
                details=anomaly.details,
                created_at=datetime.now().isoformat(),
            )
            alerts.append(alert)

        # 控制台输出
        self._print_alerts(alerts)

        # 持久化
        out_path = Path(project_path) / "output" / "alerts.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([asdict(a) for a in alerts], f, ensure_ascii=False, indent=2)

        # Webhook 推送
        if self.config.get("webhook_url"):
            self._send_webhook(alerts)

        # LLM 生成摘要
        if self.config.get("api_key"):
            summary = self._ai_summary(alerts)
            if summary:
                summary_path = Path(project_path) / "output" / "alert_summary.txt"
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                with open(summary_path, "w", encoding="utf-8") as f:
                    f.write(summary)
                print(f"\n  AI 摘要已保存: {summary_path}")

        critical = sum(1 for a in alerts if a.severity == "critical")
        warnings = sum(1 for a in alerts if a.severity == "warning")
        print(f"\n  告警统计: critical={critical}, warning={warnings}, total={len(alerts)}")

        return alerts

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _classify_severity(self, score: float) -> str:
        for level, threshold in self.SEVERITY_THRESHOLDS.items():
            if score >= threshold:
                return level
        return "info"

    def _build_message(self, anomaly: Anomaly, severity: str) -> str:
        emoji = {"critical": "!!!", "warning": "!", "info": "."}
        return (
            f"[{emoji.get(severity, '')} {severity.upper()}] "
            f"指标 {anomaly.metric} 异常: "
            f"值={anomaly.value:.2f}, 检测方法={anomaly.method}, "
            f"严重度={anomaly.score:.2f}"
        )

    def _print_alerts(self, alerts: list[Alert]):
        if not alerts:
            print("  未检测到异常，无需告警。")
            return

        print("\n  " + "=" * 56)
        print("  AnomalyForge 告警报告")
        print("  " + "=" * 56)
        for alert in alerts:
            prefix = {"critical": "[CRIT]", "warning": "[WARN]", "info": "[INFO]"}
            print(f"  {prefix.get(alert.severity, '')} {alert.message}")
        print("  " + "=" * 56)

    def _send_webhook(self, alerts: list[Alert]):
        """通过 Webhook 推送告警（如飞书/钉钉/Slack）。"""
        import requests

        url = self.config["webhook_url"]
        payload = {
            "msg_type": "text",
            "content": {
                "text": "\n".join(a.message for a in alerts[:10])  # 限制条数
            },
        }
        try:
            resp = requests.post(url, json=payload, timeout=10)
            resp.raise_for_status()
            print(f"  Webhook 推送成功: {resp.status_code}")
        except Exception as e:
            print(f"  Webhook 推送失败: {e}")

    def _ai_summary(self, alerts: list[Alert]) -> str:
        """调用 LLM 生成告警摘要和处理建议。"""
        alert_text = "\n".join(a.message for a in alerts)
        prompt = (
            f"以下是系统检测到的异常告警列表:\n\n{alert_text}\n\n"
            f"请给出:\n1. 异常总体评估\n2. 最需要关注的问题\n3. 处理建议"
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
                return msg.content[0].text
            else:
                import openai
                client = openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
                resp = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1024,
                )
                return resp.choices[0].message.content
        except Exception as e:
            print(f"  AI 摘要生成失败: {e}")
            return ""
