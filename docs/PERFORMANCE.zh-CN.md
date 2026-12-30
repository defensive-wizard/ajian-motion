# 角色表演

[JSON](../examples/performance/survivor.json) · [Presets](../examples/performance/presets.json)

```powershell
python motion.py --sequence examples/performance/survivor.json --out local/survivor02/take.json
python motion.py --check local/survivor02/take.json
python motion.py --sequence examples/performance/survivor.json --out local/survivor02/take.bvh
python tests/performance.py
python tests/performance_demo.py local/performance02
Start-Process local/performance02/preview.html
```

使用新目录。移除 performance 即恢复原有序列。支持非循环程序动作。

- performance.preset 可选 relaxed、alert、exhausted、injured-left、loaded。actor 可覆盖预设。confidence 控制准备姿势，urgency 控制步频和制动，alertness 控制视线，aggression 控制前倾，experience 控制修正，fatigue 控制步幅和呼吸。范围 0–1，默认 0。loadKg 为 0–30，occupied 是 left/right 列表。injury 含 side 和 severity（0–1），设 null 清除。gaze 是目标名称。
- events 的 at 为秒或 touchdown。将上一份测量文件的 memory.resume 填入 resume 可覆盖 actor。无需时移除 events 和 resume。secondary 设 false 关闭额外延迟和手指响应。接触优先，避免同手重叠任务。
- 删除 tasks 和 objects 关闭环境。单位米，+Z 向前、+Y 向上，支持在 idle 区间向前越障一次。箱体以底面中心 xyz 和 size（宽高深）描述，攀上平台用 platform true。台阶用 z 和 rise，坡面用 grade，墙面用固定 Z 的掌心锚点 xyz，门用 xyz、hinge、degrees，拾取物用 xyz 和可选 velocity（米/秒）。任务含 start、end（秒）、target、side、越障距离 distance（米）。
- 检查 checker 和 failures。performance-diagnostic 需复核。碰撞检查采样骨骼和脚底，不包含皮肤和手指体积。无眼球和装备专用通道，以头部表达视线。
