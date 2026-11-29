"""
03_postprocess.py
学習後の後処理（モデル出力後の事後処理）

やること:
  1) train_meta.json を読み込み、best.pt で val を再評価
  2) 指標を deployment/metrics.txt に保存
  3) best.onnx を deployment/ にコピー
  4) onnx2kmodel が使える環境なら実行して model.zip を生成
  5) 次の手順（HUSKYLENSへのインストール）を表示
"""

import json
import shutil
import subprocess
from pathlib import Path

from ultralytics import YOLO

BASE       = Path(__file__).resolve().parent
DEPLOY_DIR = BASE / "deployment"
DATA_YAML  = BASE / "dataset" / "dataset.yaml"   # dataset_split → dataset


def load_meta():
    p = BASE / "train_meta.json"
    if not p.exists():
        raise FileNotFoundError("train_meta.json がありません。先に 02_train.py を実行してください。")
    return json.loads(p.read_text(encoding="utf-8"))


def evaluate(best_pt, imgsz):
    model = YOLO(str(best_pt))
    r = model.val(data=str(DATA_YAML), imgsz=imgsz, device=0, verbose=False)
    return {
        "mAP50":     float(r.box.map50),
        "mAP50-95":  float(r.box.map),
        "precision": float(r.box.mp),
        "recall":    float(r.box.mr),
    }


def try_onnx2kmodel(onnx_path):
    """onnx2kmodel を呼び出せるか確認する。引数は環境依存なので要調整。"""
    # 1) PATH 上のコマンド
    exe = shutil.which("onnx2kmodel")
    if exe:
        cmd = [exe, str(onnx_path)]
    else:
        # 2) pip モジュールとして入っているか
        try:
            subprocess.run(
                ["python", "-m", "onnx2kmodel", "--help"],
                capture_output=True, check=True, timeout=10,
            )
            cmd = ["python", "-m", "onnx2kmodel", str(onnx_path)]
        except Exception:
            print("[SKIP] onnx2kmodel が見つかりません。手動で変換してください。")
            return None

    # 実際の引数は onnx2kmodel のバージョンで異なる。例:
    # onnx2kmodel -i best.onnx --chip k230 --input-shape 1,3,320,320 -o model.zip
    print(f"[RUN] {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True, cwd=DEPLOY_DIR)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] onnx2kmodel 失敗: {e}")
        print("       引数は環境に合わせて調整してください。")
        return None

    zips = list(DEPLOY_DIR.glob("*.zip"))
    return zips[0] if zips else None


def main():
    meta = load_meta()
    save_dir = Path(meta["save_dir"])
    onnx_src = Path(meta["onnx_path"])
    best_pt  = save_dir / "weights" / "best.pt"

    DEPLOY_DIR.mkdir(exist_ok=True)

    print("[EVAL] best.pt で val を評価中...")
    m = evaluate(best_pt, meta["imgsz"])

    report = (
        f"run_name : {meta.get('run_name', '-')}\n"
        f"save_dir : {save_dir}\n"
        f"mAP50    : {m['mAP50']:.4f}\n"
        f"mAP50-95 : {m['mAP50-95']:.4f}\n"
        f"Precision: {m['precision']:.4f}\n"
        f"Recall   : {m['recall']:.4f}\n"
    )
    print(report)
    (DEPLOY_DIR / "metrics.txt").write_text(report, encoding="utf-8")

    dst_onnx = DEPLOY_DIR / "best.onnx"
    shutil.copy(onnx_src, dst_onnx)
    print(f"[COPY] {dst_onnx}")

    model_zip = try_onnx2kmodel(dst_onnx)
    if model_zip is None:
        print("\n[NEXT] 手動で onnx2kmodel を実行し、model.zip を deployment/ に置いてください。")
    else:
        print(f"\n[NEXT] {model_zip.name} を HUSKYLENS 2 の storage/installation_package/ にコピーしてください。")

    print(f"\n[DONE] デプロイ用フォルダ: {DEPLOY_DIR}")


if __name__ == "__main__":
    main()