# 連続モーション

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

毎回新しいフォルダーを使います。index.html でスケルトンのみを選び、after.json を開きます。最後の 3 コマンドで同期比較を作成して開きます。従来のコマンドでは --sequence を省きます。Python API は movement.sequence.generate(spec, base) で、パスは pathlib を使います。追加の実行依存はありません。

- 開始は 0 または直前の終了時刻です。end は固定終了時刻、ramp は変速時間で単位は秒です。30 または 60 fps の最寄りのフレームに丸め、終端は一度だけ含めます。speed は m/s、heading は +Z から +X への絶対角度です。停止後に旋回します。loop は単一の等速歩行または走行用です。反復時は変位を累積し重複する終端を省きます。
- seed、初期支持側 support、接地区間 contacts の side、start、end を指定できます。wave は片腕に適用し、既存の 1.2–18 秒の制限に従います。pin は手首を世界または指定した prop のローカル xyz 座標に固定します。単位はメートルです。
- clip、jump、land にはレシピからの相対パスで 51 関節の密な JSON を指定します。in は素材の開始秒、flex は最大 0.25 秒の探索幅です。素材の contacts は毎フレーム左右の組で、−1 は空中、0 はかかと、1 は母趾球、2 はつま先です。省略時は高さと速度のヒステリシスから推定します。windows の既定秒数は legs 0.14、pelvis 0.20、spine 0.27、arms 0.34、head 0.21 です。不一致なら一歩か着地を追加します。.metrics.json の failures と checker を確認します。
- JSON はメートル、+Y 上、床 Y=0、+X 右、+Z 前、ローカル XYZW、骨盤の絶対移動です。BVH はセンチメートル、ZXY 度で小道具を含みません。Cascadeur または Unity/ALS でレスト姿勢、縮尺、軸を確認し、必要なら接地ルートを抽出します。コントローラーとの移動の二重適用を避け、リターゲット後に接地を確認します。
