# 動画からのカメラ軌跡と3D特徴点の復元

入力は1本の動画です。背景の特徴点を過去のフレームから検索し、画像の対応とカメラ姿勢を同時に推定します。

[乗車映像の3Dビューアー](https://temesotejam.github.io/mast3r-photo-to-3d/coaster-video-only.html) · [比較結果と数値一式](https://github.com/temesotejam/mast3r-photo-to-3d/tree/coaster-visual-loops/experiments/coaster/results/video-only) · [GitHub Actionsで実行](https://github.com/temesotejam/mast3r-photo-to-3d/actions/workflows/coaster-video-only.yml)

## 一般の動画

Python 3.11で次を実行します。出力先には新しいディレクトリを指定してください。

```sh
python -m pip install numpy==1.26.4 opencv-python-headless==4.10.0.84 pycolmap==4.0.2
python experiments/coaster/visual_loops/reconstruct_video.py input.mp4 run --rate 5
```

動画のフレームレートと画像サイズを読み取り、通常は毎秒5枚を使用します。動画内で作った画像検索用の辞書で8秒以上離れた画像を探し、近隣フレームの対応と合わせて幾何検証と多視点最適化を行います。結果は `run/geometry/` の姿勢CSV、観測時刻を含む3D特徴点NPZ、過去に観測された点の再観測集計です。座標は各モデル内の相対値です。モデルが途切れたときは、直接復元できた時刻だけを出力します。

## スチールドラゴン2000の乗車映像

今回の303秒・640×360・30 fpsの映像向けに、固定の車体マスク、巻き上げ・惰性走行の区間、高速区間の15 fps抽出、奥行きと鉛直の推定、方位と駅での再観測の補正を追加しました。これらの設定は別の車両・映像で要検証です。

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'numpy<2' scipy==1.13.1 pycolmap==4.0.2 opencv-python==4.10.0.84 Pillow transformers==4.52.4 'git+https://github.com/cvg/GeoCalib.git@1dedb29f94fc11b896c5f572005978aeebccd67f'
python experiments/coaster/visual_loops/reconstruct_video.py ride.mp4 ride-run --steel-dragon
```

全区間のカメラ中心、姿勢、時刻ごとの画像観測フラグは `ride-run/motion/fused.npz` に入ります。途中経過には場面によって大きなずれが残ります。評価基準や比較値は上記の数値一式を参照してください。作業用ディレクトリの `scratch/images` には動画から抽出した画像が入るため、GitHub Actionsが返す成果物は数値ファイルに限定しています。

COLMAPのCPU実装、Depth Anything V2 Metric Outdoor Small、GeoCalibを使用しています。

[COLMAP](https://github.com/colmap/colmap) · [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf) · [GeoCalib](https://github.com/cvg/GeoCalib)
