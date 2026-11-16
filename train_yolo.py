import os
from ultralytics import YOLO

def main():
    # 1. 超軽量なYOLOv8 nanoのベースモデルを読み込み
    print("--- Loading YOLOv8 Model ---")
    model = YOLO("yolov8n.pt")

    # 2. RTX 3060Ti (GPU) を使ってトレーニングを実行
    print("--- Training Start ---")
    results = model.train(
        # data="./dataset/dataset.yaml", # train, val が同一データのデータセット
        data="./dataset_split/dataset.yaml", # train, val が分割されたデータセット
        epochs=100,         # 画像枚数に応じて調整（50〜100）
        imgsz=320,          # HuskyLens 2 (K230) 用に軽量な320x320で学習
        batch=16,
        device=0,           # NVIDIA GPU指定 (RTX 3060Ti)
        project="runs/train",
        name="trash_model"
    )

    # 3. 実際に出力された best.pt の本当の保存パスを取得
    # （Ultralyticsが runs/detect/runs/train/... に自動出力するため、resultsオブジェクトから直接パスを取得）
    best_pt_path = os.path.join(results.save_dir, "weights", "best.pt")
    
    # フォールバック（万が一パスが見つからない場合は直打ち指定）
    if not os.path.exists(best_pt_path):
        best_pt_path = r"D:\program\2026_CapstoneProject\Python\runs\detect\runs\train\trash_model\weights\best.pt"

    print(f"Loading best weights from: {best_pt_path}")
    best_model = YOLO(best_pt_path)

    # 4. HuskyLens 2 変換ツール用の ONNX フォーマットにエクスポート
    print("--- Exporting to ONNX ---")
    onnx_path = best_model.export(
        format="onnx",
        imgsz=320,
        dynamic=False,
        simplify=True
    )
    
    print(f"ONNX Model successfully saved at: {onnx_path}")

if __name__ == "__main__":
    main()