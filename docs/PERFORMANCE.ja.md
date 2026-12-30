# 演技の調整

[JSON](../examples/performance/survivor.json) · [Presets](../examples/performance/presets.json)

```powershell
python motion.py --sequence examples/performance/survivor.json --out local/survivor02/take.json
python motion.py --check local/survivor02/take.json
python motion.py --sequence examples/performance/survivor.json --out local/survivor02/take.bvh
python tests/performance.py
python tests/performance_demo.py local/performance02
Start-Process local/performance02/preview.html
```

新しいフォルダーを使います。performance を削除すると従来のシーケンスに戻ります。非ループの手続き型動作に対応します。

- performance.preset は relaxed、alert、exhausted、injured-left、loaded です。actor で上書きします。confidence は準備姿勢、urgency は歩調と制動、alertness は視線、aggression は前傾、experience は補正、fatigue は歩幅と呼吸に作用します。各 0–1、初期値 0 です。loadKg は 0–30、occupied は left/right の配列です。injury は side と severity（0–1）で、null で解除します。gaze は対象名です。
- events の at は秒または touchdown です。resume に前の計測ファイルの memory.resume を設定すると actor より優先します。不要なら events と resume を削除します。secondary を false にすると追加の遅れと手指の反応を無効化します。接触を優先し同じ手の指定を重ねないでください。
- tasks と objects を削除すると環境を無効化します。メートル、+Z 前、+Y 上で idle 中に一度越えます。箱は底面中心 xyz と size（幅、高さ、奥行き）、よじ登りは platform true です。段差は z と rise、坂は grade、壁は一定 Z の掌位置 xyz、ドアは xyz と hinge と degrees、拾う物は xyz と任意の velocity（m/s）です。タスクに start、end（秒）、target、side、越える距離 distance（m）を指定します。
- checker と failures を確認します。performance-diagnostic は要確認です。骨と足裏の離散検査で皮膚と指の体積は含みません。眼球と装備の専用チャンネルはなく、視線には頭を使います。
