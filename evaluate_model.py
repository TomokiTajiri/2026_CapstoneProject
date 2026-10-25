from ultralytics import YOLO
import os

MODEL_PATH = r"D:\program\2026_CapstoneProject\Python\runs\detect\runs\train\trash_model-6\weights\best.pt"
DATA_YAML  = r"D:\program\2026_CapstoneProject\Python\dataset\dataset.yaml"

def main():
    model = YOLO(MODEL_PATH)

    # workers=0 でWindowsのマルチプロセス問題を回避
    metrics = model.val(
        data=DATA_YAML,
        imgsz=320,
        batch=16,
        conf=0.25,
        iou=0.45,
        plots=True,
        save_json=False,
        workers=0,              # ★ Windowsでは必須
        project="runs/val",
        name="trash_eval"
    )

    # ---- 人間向けサマリー ----
    print("\n" + "=" * 60)
    print("📊 モデル性能サマリー")
    print("=" * 60)
    print(f"mAP@50        : {metrics.box.map50:.4f}")
    print(f"mAP@50-95     : {metrics.box.map:.4f}")
    print(f"Precision (平均): {metrics.box.mp:.4f}")
    print(f"Recall   (平均): {metrics.box.mr:.4f}")

    # クラス別 AP@50
    print("\n--- クラス別 AP@50 ---")
    if hasattr(metrics.box, "ap50") and metrics.box.ap50 is not None:
        for i, name in metrics.names.items():
            ap = metrics.box.ap50[i] if i < len(metrics.box.ap50) else float("nan")
            print(f"  {name:15s}: {ap:.4f}")
    else:
        print("  （クラス別APを取得できませんでした）")

    # 混同行列（カウント）
    print("\n--- 混同行列（行=正解, 列=予測, 最終列=背景/未検出） ---")
    cm = metrics.confusion_matrix.matrix.astype(int)
    names = list(metrics.names.values())

    # ヘッダー
    print(f"{'':>12s}", end="")
    for name in names:
        print(f"{name:>12s}", end="")
    print(f"{'背景':>12s}")

    # 本体
    for i, name in enumerate(names):
        print(f"{name:>12s}", end="")
        for j in range(cm.shape[1]):
            print(f"{cm[i, j]:>12d}", end="")
        print()

    print(f"\n📁 可視化結果の保存先: {metrics.save_dir}")

if __name__ == "__main__":
    main()