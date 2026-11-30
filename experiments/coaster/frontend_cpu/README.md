# MASt3R-SLAMのフロントエンドをCPUで試す

公式実装の `FrameTracker` が画像を照合し、キーフレームに対するカメラ姿勢を推定します。CPU実験では反復投影・特徴照合・Sim(3)変換をPyTorchで実装しています。照合の内積は単精度で集計するため、公式CUDA版と丸めが異なります。上流実装は `rmurai0610/MASt3R-SLAM@e6f4e3d474fad0e11f561482012be864ba8c3f17` です。

GitHub Actionsの動作確認には既存の公開ETH3D中庭写真4枚を使います。写真のCSVの先頭列は画像番号です。映像のCSVにはデコーダが返した動画先頭からの秒数を記録します。追跡不能になった時点で打ち切り、最後に得たカメラ位置を欠損区間へ流用しません。位置は初期カメラ座標系の右・下・前です。動画版は保存した姿勢と画像追跡区間を既存の採点スクリプトに渡せます。フレーム間引きの既定値は5 Hz、点マップは縦横2画素ごとに使います。

この実験で測るのは連続追跡です。公式SLAM全体の評価には、再位置推定、ループ検出、大域最適化を含む実行が別途必要です。

```sh
python scripts/setup_cpu.py
git clone --filter=blob:none --no-checkout https://github.com/rmurai0610/MASt3R-SLAM vendor/mast3r-slam
git -C vendor/mast3r-slam sparse-checkout set mast3r_slam config
git -C vendor/mast3r-slam checkout --detach e6f4e3d474fad0e11f561482012be864ba8c3f17
python experiments/coaster/frontend_cpu/check_ops.py
python experiments/coaster/frontend_cpu/track.py --slam-dir vendor/mast3r-slam --video ride.mp4 --output results/ride
```

参考文献はRiku Murai、Eric Dexheimer、Andrew J. Davisonによる「MASt3R-SLAM」（CVPR 2025）です。照合演算のCPU移植には上流と同じCC BY-NC-SA 4.0を適用します。[論文と実装](https://github.com/rmurai0610/MASt3R-SLAM)・[ライセンス](https://creativecommons.org/licenses/by-nc-sa/4.0/)
