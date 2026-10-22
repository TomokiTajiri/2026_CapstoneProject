import os
import cv2
import shutil
from ultralytics import YOLO

# フォルダパスの設定
BASE_DIR = r"D:\program\2026_CapstoneProject\Python"
SAMPLE_DIR = os.path.join(BASE_DIR, "test_samples")
RESULT_DIR = os.path.join(BASE_DIR, "test_results")

# 自動フォルダ作成
os.makedirs(SAMPLE_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

def test_image_inference():
    # 1. モデルパスの指定 (.onnx または .pt)
    model_path = os.path.join(BASE_DIR, r"runs\detect\runs\train\trash_model\weights\best.onnx")
    if not os.path.exists(model_path):
        model_path = os.path.join(BASE_DIR, r"runs\detect\runs\train\trash_model\weights\best.pt")
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # 2. テスト用画像の探索（test_samples フォルダ内から画像を検索）
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    sample_images = [os.path.join(SAMPLE_DIR, f) for f in os.listdir(SAMPLE_DIR) if f.lower().endswith(valid_exts)]

    # もし test_samples フォルダが空なら dataset/images から1枚コピーして用意
    if not sample_images:
        dataset_img = os.path.join(BASE_DIR, r"dataset\images\test_sample.jpg")
        if os.path.exists(dataset_img):
            default_sample = os.path.join(SAMPLE_DIR, "sample_01.jpg")
            shutil.copy(dataset_img, default_sample)
            sample_images.append(default_sample)
            print(f"サンプル画像を自動配置しました: {default_sample}")
        else:
            print(f"フォルダ {SAMPLE_DIR} にテスト用画像を配置してください。")
            return

    # 3. テスト画像ごとに推論を実行＆保存
    for img_path in sample_images:
        filename = os.path.basename(img_path)
        print(f"\n--- Running Inference on: {filename} ---")
        
        # ONNX / PyTorch 推論実行
        results = model.predict(source=img_path, imgsz=320, conf=0.25)

        for r in results:
            im_array = r.plot()
            
            # 結果画像を test_results フォルダへ保存
            save_path = os.path.join(RESULT_DIR, f"result_{filename}")
            cv2.imwrite(save_path, im_array)
            print(f"推論結果を保存しました: {save_path}")

            # 画面表示（キー入力で次へ）
            cv2.imshow("YOLO ONNX Test Result", im_array)
            print("キーを押すと次の画像に進みます...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

if __name__ == "__main__":
    test_image_inference()