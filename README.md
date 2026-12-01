# pairwise-sugar-painting

## 领域

游戏、图形与多媒体

## 主题

糖画的骨架归一与糖温查表

## 说明

骨架按色温归一后细化、查找表按当前糖温重查、高光按双曝光合成恢复。

初始状态下 `imaging/sugar.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。

## 修复点与实现对应

纯标准库实现（无 numpy/PIL 依赖），六个故障与修复一一对应：

| 故障 | 函数 | 修复方式 |
| --- | --- | --- |
| 固定灰度阈值细化，糖温致同笔两帧粗细不同 | `sgr_skeleton_norm` | 灰世界白平衡做色温归一 → Otsu 逐帧自适应阈值 → 形态学闭运算桥接断点 → Zhang-Suen 细化 |
| LUT 按上一帧糖温查表，降温段颜色滞后偏红 | `sgr_lut_current` | 按时间戳取当前时刻最新异步探头读数，一阶惯性环节补偿颜色滞后，线性插值并钳位 |
| 背光高光过曝打断线条中心、骨架分叉 | `sgr_hdr_merge` | 常规/欠曝双曝光按曝光比合成，饱和像素用欠曝帧恢复 |
| 固定 Hessian 阈值漏检薄区细裂纹 | `sgr_crack_thickness` | 局部灰度均值作厚度代理，Hessian 谷线响应与阈值均按局部厚度归一 |
| 异步解码按到达顺序选帧，结果不确定 | `sgr_frame_order` | 按 `(拍摄序号 seq, 拍摄时间 ts, 到达序号)` 确定性排序选帧 |
| 批次按墙钟时间对不齐 | `sgr_temp_batch` | 以各批次糖温峰值时刻为 landmark 平移重采样，按糖温曲线对齐 |

其余函数为流水线组装：`load/build/render/validate/metrics/audit/fallback/
determinism/replay_sugar`，其中 `fallback_sugar` 保留保守旧策略作为降级对照，
`audit_sugar` 逐条给出六个修复的证据，`determinism_sugar` 用重复构建深比较证明
结果可复现。所有函数对残缺输入降级处理而不抛异常，且不使用随机数或墙钟时间
（时间一律由参数注入）。

