# 接口与数据契约规范（`slab_defect_calib`）

## 1. 核心数据契约

### 1.1 原始铸坯检测记录（`RawSlabObservation`）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `slab_id` | `str` | 铸坯唯一编号（如 `SLAB-20261208-0001`） |
| `heat_id` | `str` | 炼钢炉次号（如 `HEAT-904`） |
| `grade_code` | `str` | 钢种牌号（如 `Q355B`、`IF_AUTO`、`SILICON_30W`） |
| `camera_id` | `str` | 线扫机位标识（`TOP_WIDE` / `BOTTOM_WIDE` / `NARROW_LEFT` / `NARROW_RIGHT` / `CORNER_OBLIQUE`） |
| `cast_ts` | `float` | 铸坯出坯扫描事件时间戳（UNIX 秒，用于因果滑窗排序） |
| `ingest_ts` | `float` | 视觉系统记录到达时间戳（UNIX 秒，可晚于 `cast_ts`） |
| `raw_logit` | `float` | 视觉模型原始瑕疵得分（允许极大跨度实数） |
| `features` | `dict[str, float \| None]` | 原始物理与表观通道测量值 |
| `feature_units` | `dict[str, str]` | 各通道单位标注（如 `um`、`mm`、`K`、`C`、`klux`、`lux`） |
| `defect_class` | `str` | 初筛瑕疵形态（`longitudinal_crack`、`transverse_crack`、`slag_inclusion`、`scale_pit`、`clean`） |

### 1.2 三态特征编码（`FeatureState`）

- `observed`：有效测量值，已统一至标准物理单位。
- `missing_not_measured`：字段为空（`None`）或该机位未覆盖此通道，不参与数值累加且不视为零。
- `sensor_stuck_sentinel`：触发硬件故障哨兵码或非有限值（`NaN`/`Inf`），单独计入故障通道占比，绝不混入正常特征统计。

### 1.3 钢种校准策略版本（`GradePolicyVersion`）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `grade_code` | `str` | 钢种牌号 |
| `version` | `int` | 钢种单调递增版本号（自 1 起） |
| `policy_epoch` | `int` | 全局状态纪元，每次发布、灰度切换或回滚严格递增 |
| `status` | `str` | `ACTIVE` / `CANARY` / `ROLLED_BACK` / `ARCHIVED` |
| `temperature` | `float` | 校准温度缩放系数（> 0） |
| `slope` | `float` | 校准斜率参数 |
| `intercept` | `float` | 校准偏置参数 |
| `spot_threshold` | `float` | 局部点修概率阈值 |
| `full_threshold` | `float` | 全面修磨概率阈值 |
| `scrap_threshold` | `float` | 降级/判废概率阈值 |
| `feature_scales` | `dict[str, float]` | 各通道物理缩放倍率 |
| `feature_offsets` | `dict[str, float]` | 各通道零点平移偏置 |
| `canary_ratio` | `float` | 灰度生效比例（`0.0`–`1.0`） |

### 1.4 最终修磨判级结果（`ScarfingDecision`）

裁决枚举（`ScarfingAction`）：

- `DIRECT_HOT_CHARGE`：合格热送直装
- `SPOT_SCARF`：局部点修
- `FULL_SURFACE_SCARF`：全表面火焰修磨
- `HOLD_METALLURGY_REVIEW`：分布外或高风险拦截，转冶金人工复核
- `SCRAP_DOWNGRADE`：重度裂纹降级或判废

## 2. CLI 子命令规范

所有命令默认将 SQLite 状态目录定位至 `DATA_DIR` 或系统临时目录，不在源码目录内写入任何文件，退出码 `0` 表示成功并向标准输出打印 JSON：

- `python3 -m slab_defect_calib.cli demo [--data-dir PATH]`
  执行多钢种连铸坯样本流接入、概率校准、漂移评估、修磨判级、策略版本发布与回滚缓存失效演示，输出含 `"ok": true` 的结构化报告。
- `python3 -m slab_defect_calib.cli bench [--items 600] [--data-dir PATH]`
  在指定铸坯条数下测量端到端耗时、吞吐（items/s）、单条 P95 时延（ms）与峰值堆内存（KB），输出含 `"ok": true` 的性能报告。
- `python3 -m slab_defect_calib.cli fuzz [--seed 42] [--iterations 40] [--data-dir PATH]`
  执行随机乱序、任意切块等价对拍、高基准偏移精度、极端得分有界性、零方差通道与异常观测隔离核验，输出含 `"ok": true`、各项不变量结果与隔离计数。
- `python3 -m slab_defect_calib.cli serve [--host 0.0.0.0] [--port 8000] [--data-dir PATH]`
  启动标准库多线程 HTTP 服务。

## 3. HTTP API 规范

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /healthz` | 服务存活检查与 SQLite WAL 账本状态 |
| `GET /routes` | 返回全部已注册 HTTP 路由清单 |
| `POST /api/v1/slabs/evaluate` | 批量提交铸坯检测记录，返回校准得分、分布外标记、漂移级别与修磨裁决 |
| `GET /api/v1/decisions` | 按 `grade_code` 或 `slab_id` 查询持久化判级快照 |
| `GET /api/v1/policies` | 查询各钢种当前生效策略与版本纪元 |
| `POST /api/v1/policies/publish` | 携带 `expected_version` 发布钢种新校准参数版本并同步刷新缓存 |
| `POST /api/v1/policies/rollback` | 回滚指定钢种策略版本并作废旧纪元统计与校准缓存 |
| `GET /api/v1/drift/status` | 查询指定钢种最新炉次滑窗漂移诊断报告 |
| `POST /api/v1/feedback` | 登记或撤回实验室复检因果反馈并支持回溯重算 |
