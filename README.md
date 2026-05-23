# AnomalyForge — 多Agent协作异常检测流水线

基于 Claude Code / DeepSeek API / MiMo-v2.5的多智能体时序异常检测流水线，实现数据采集→行为画像→异常检测→告警推送的全自动化闭环。

## 架构

```
Collector → Profiler → Detector → Alerter
```

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
python -m src.main run ./demo/sample_metrics
```

## Agent 说明

- **Collector**: 采集多源时序指标数据（Prometheus、API、文件），统一为标准 DataFrame
- **Profiler**: 构建指标基线画像，计算统计特征、周期性、趋势等
- **Detector**: 基于统计 + AI 模型进行多维度异常检测（Z-Score、IQR、IsolationForest、LLM 判断）
- **Alerter**: 评估异常严重等级，生成告警并推送（日志/Webhook/控制台）

## 技术栈

- Python 3.10+
- pandas / numpy — 时序数据处理
- scikit-learn — 统计异常检测
- Claude Code / DeepSeek API / MiMo-v2.5 — LLM 驱动的智能分析
- pydantic — 数据模型校验
