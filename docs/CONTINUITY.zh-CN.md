# 连续动作

[locomotion](../examples/continuity/locomotion.json) · [wave](../examples/continuity/wave.json) · [loop](../examples/continuity/loop.json) · [JSON Schema](../examples/continuity/schema.json)

```powershell
python motion.py --sequence examples/continuity/locomotion.json --out local/take01/after.json
python motion.py --check local/take01/after.json
python motion.py --sequence examples/continuity/locomotion.json --out local/take01/after.bvh
python tests/continuity.py
python tests/benchmark_sequence.py local/take01
python tests/preview_sequence.py local/take01
Start-Process local/take01/preview.html
```

每次使用新目录。打开 index.html，选择仅骨架，再打开 after.json。最后三条命令生成并打开同步对比。旧命令无需 --sequence。Python 接口为 movement.sequence.generate(spec, base)，路径使用 pathlib。无需新运行依赖。

- 动作从零或上一段结束时开始。end 是固定结束时间，ramp 是变速时长，均以秒计。按 30 或 60 fps 取最近帧，包含唯一末帧。speed 为米/秒，heading 为从 +Z 向 +X 的绝对角度。先刹停再转身。loop 适用于单段匀速走或跑，重复时累加位移并跳过重复末帧。
- seed 控制随机种子，support 指定初始支撑侧，contacts 用 side、start、end 指定支撑区间。wave 只覆盖单臂，沿用 1.2–18 秒场景限制。pin 将手腕固定在世界或指定 prop 的局部 xyz 坐标，单位为米。
- clip、jump、land 需要相对配方路径的 51 关节稠密 JSON。in 指定源起点，flex 允许最多 0.25 秒的裁剪搜索。源 contacts 每帧为左右脚编号，−1 腾空、0 脚跟、1 前掌、2 脚尖。缺省时根据高度和速度滞回推断。windows 默认秒数为 legs 0.14、pelvis 0.20、spine 0.27、arms 0.34、head 0.21。不兼容时补步或落地。检查 .metrics.json 中的 failures 和 checker。
- JSON 使用米、+Y 向上、地面 Y=0、+X 向右、+Z 向前、局部 XYZW 和骨盆绝对位移。BVH 使用厘米和 ZXY 角度，无道具。在 Cascadeur 或 Unity/ALS 中映射静止姿势、检查比例和轴向。按需提取地面根节点，避免控制器重复施加位移，重定向后复查脚部。
