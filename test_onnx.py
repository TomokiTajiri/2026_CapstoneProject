import os
import cv2
from ultralytics import YOLO

# パス設定（test_onnx フォルダと results サブフォルダ）
BASE_DIR = r"D:\program\2026_CapstoneProject\Python"
TEST_ONNX_DIR = os.path.join(BASE_DIR, "test_onnx")
RESULT_DIR = os.path.join(TEST_ONNX_DIR, "results")

# 自動フォルダ作成（results サブフォルダを自動生成）
os.makedirs(TEST_ONNX_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

def test_image_inference():
    # 1. モデルパスの指定 (.onnx または .pt)
    model_path = os.path.join(BASE_DIR, r"runs\detect\runs\train\trash_model-2\weights\best.onnx")
    if not os.path.exists(model_path):
        model_path = os.path.join(BASE_DIR, r"runs\detect\runs\train\trash_model-2\weights\best.pt")
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # 2. test_onnx フォルダ内の sample.jpg (または他の画像) を取得
    sample_img_path = os.path.join(TEST_ONNX_DIR, "sample.jpg")

    if not os.path.exists(sample_img_path):
        print(f"エラー: {sample_img_path} が見つかりません。")
        print(f"'{TEST_ONNX_DIR}' フォルダに 'sample.jpg' という名前でテスト用画像を配置してください。")
        return

    print(f"\n--- Running Inference on: {os.path.basename(sample_img_path)} ---")
    
    # ONNX / PyTorch 推論の実行
    results = model.predict(source=sample_img_path, imgsz=320, conf=0.25)

    for r in results:
        im_array = r.plot()
        
        # 3. 判定結果画像を test_onnx/results/ フォルダへ保存
        save_path = os.path.join(RESULT_DIR, "result_sample.jpg")
        cv2.imwrite(save_path, im_array)
        print(f"推論結果を保存しました: {save_path}")

        # 画面表示（キー入力で終了）
        cv2.imshow("YOLO ONNX Test Result", im_array)
        print("キーを押すと画面を閉じます...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    test_image_inference()