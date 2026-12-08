> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 钢铁连铸坯表观瑕疵检出置信校准与批序等价裁决 (`slab_defect_calib`)

面向热轧连铸生产线线扫视觉质检场景的纯 Python 3.11 标准库统计校准与修磨判级服务。系统接收多机位线扫相机产生的连铸坯表观瑕疵原始得分流，经乱序对齐、三态缺失识别、批序等价统计归并、钢种尺度归一化、多机位采样偏置纠偏、溢出安全概率校准、炉次漂移监测与成本敏感分级裁决，输出可追溯、幂等持久化的铸坯修磨建议。

## 系统能力

- **乱序接入与异构量纲统一**：解析带炉次、钢种、机位编号及事件时间/到达时间的原始检测流，将不同测温、照度、尺寸单位统一至标准物理量纲，并区分正常观测、未采集缺失与传感器卡死哨兵值。
- **批序与切块等价统计**：在线维护各钢种与通道的均值、方差、偏度、峰度及协方差汇总，无论记录逐条流入、乱序重排或任意切块并行归并，统计结果在浮点精度内保持一致，且对高基准偏移量与零方差恒定通道提供数值保护。
- **跨钢种缩放与机位纠偏**：在各钢种独立参数下保持尺度与平移不变性；结合多机位照明/角度采样倾向修正样本选择偏置，并对小批量特种钢种向全局先验平滑收缩。
- **极端得分校准与分布外拒判**：对超大跨度原始模型得分进行数值稳健概率映射，并识别超出特征支撑域或传感器异常占比过高的分布外铸坯，强制转入冶金人工复核而非直接热送。
- **因果漂移监测与版本联动**：严格按铸坯生产事件时间划分炉次滑窗，阻断迟到实验室复检反馈向历史窗口泄漏，支持误报反馈撤回与回溯重算；基于 SQLite WAL 管理各钢种校准参数版本与乐观锁回滚，版本切换自动失效下游统计与校准缓存。

## 目录结构

```text
.
├── config/defaults.json              # 默认钢种阈值、机位先验与修磨成本配置
├── docs/
│   ├── DESIGN.md                     # 架构拓扑、跨模块版本传播与不变量设计
│   └── SPEC.md                       # 数据契约、CLI 协议与 HTTP API 规范
├── src/slab_defect_calib/
│   ├── caster_signal_ingest/         # 乱序接入、量纲统一与三态缺失识别
│   ├── order_free_moments/           # 批序/切块等价在线高阶矩归并引擎
│   ├── grade_robust_scaler/          # 钢种尺度平移不变归一化与零方差保护
│   ├── camera_bias_debiaser/         # 多机位采样偏置纠偏与稀有钢种收缩
│   ├── score_logit_calibrator/       # 溢出安全得分校准与分布外瑕疵拒判
│   ├── mill_drift_detector/          # 炉次滑窗因果漂移监测与退化安全
│   ├── scarfing_grade_arbiter/       # 漏判风险与修磨损耗平衡分级裁决
│   ├── slab_policy_ledger/           # SQLite WAL 策略版本、灰度与幂等判级账本
│   ├── coordinator.py                # 端到端流水线编排与跨模块版本联动
│   ├── cli.py                        # demo / bench / fuzz / serve 命令行入口
│   └── http_api.py                   # 标准库多线程 HTTP 诊断与业务服务
└── tests/                            # 分模块独立单元测试与 CLI/HTTP 集成测试
```

## 快速运行

零第三方依赖，Python 3.11+ 直接执行（所有持久化数据默认写入 `DATA_DIR` 或系统临时目录，支持源码目录只读挂载）：

```bash
# 运行完整单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 执行端到端演示链路（含参数发布、判级与回滚重算）
PYTHONPATH=src python3 -m slab_defect_calib.cli demo

# 执行吞吐、P95 时延与峰值内存基准测试
PYTHONPATH=src python3 -m slab_defect_calib.cli bench --items 600

# 执行随机切分、乱序等价与极端数值对抗验证
PYTHONPATH=src python3 -m slab_defect_calib.cli fuzz --seed 42 --iterations 40

# 启动 HTTP 服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m slab_defect_calib.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18347/healthz
curl -s http://127.0.0.1:18347/routes
```
