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
