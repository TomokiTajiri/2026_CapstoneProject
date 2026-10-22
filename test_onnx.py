import os
import cv2
from ultralytics import YOLO

def test_image_inference():
    # 1. 生成した ONNX モデル (または best.pt) のパスを指定
    # ※ ultralytics は ONNX モデル (.onnx) を直接読み込んで推論可能です！
    model_path = r"D:\program\2026_CapstoneProject\Python\runs\detect\runs\train\trash_model\weights\best.onnx"
    
    # もし best.onnx が見つからない場合は best.pt をフォールバック指定
    if not os.path.exists(model_path):
        model_path = r"D:\program\2026_CapstoneProject\Python\runs\detect\runs\train\trash_model\weights\best.pt"
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # 2. テスト用画像の読み込み (アノテーションで使用した画像や撮影したテスト画像を1枚指定)
    # ※ dataset/images 配下の画像パスを適宜指定してください
    test_img_path = r"./dataset/images/test_sample.jpg"  # ★手元にあるテスト画像のパスに変更してください

    if not os.path.exists(test_img_path):
        print(f"テスト画像が見つかりません: {test_img_path}")
        print("代わりにWebカメラによるリアルタイムテストを実行します...")
        test_webcam_inference(model)
        return

    # 3. 推論の実行 (imgsz=320, 信頼度閾値 conf=0.25)
    print("--- Running Inference on Image ---")
    results = model.predict(source=test_img_path, imgsz=320, conf=0.25)

    # 4. 検出結果の表示
    for r in results:
        # バウンディングボックスが描画された画像 (numpy array) を取得
        im_array = r.plot()
        
        # 画面に表示
        cv2.imshow("YOLOv8 ONNX Test", im_array)
        print("キーを押すと画面を閉じます...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # 結果を画像ファイルとして保存
        save_path = "onnx_test_result.jpg"
        cv2.imwrite(save_path, im_array)
        print(f"結果画像を保存しました: {save_path}")

def test_webcam_inference(model):
    """Webカメラを接続している場合にリアルタイムで判定テストを行う関数"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webカメラが開けませんでした。")
        return

    print("--- Webカメラ推論テスト開始 ('q' キーで終了) ---")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # リアルタイム推論
        results = model.predict(source=frame, imgsz=320, conf=0.25, verbose=False)
        annotated_frame = results[0].plot()

        cv2.imshow("YOLOv8 Realtime ONNX Test", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_image_inference()