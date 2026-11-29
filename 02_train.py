"""
02_train.py
データ分割（未分割時のみ） → YOLOv8n 学習 → ONNX エクスポート

使い方:
  py 02_train.py               # 未分割なら自動分割 → 学習（既に分割済みならスキップ）
  py 02_train.py --skip-split  # 未分割でも自動分割しない（既に分割済みの場合のみ有効）
  py 02_train.py --no-clip     # ラベルのクリップ処理をスキップ
"""

import argparse
import json
import random
import shutil
from pathlib import Path

from ultralytics import YOLO

# ===== 設定 =====
BASE        = Path(__file__).resolve().parent
SRC_IMAGES  = BASE / "dataset" / "images"
SRC_LABELS  = BASE / "dataset" / "labels"
SPLIT_ROOT  = BASE / "dataset"          # dataset_split ではなく dataset 直下
DATA_YAML   = SPLIT_ROOT / "dataset.yaml"

VAL_RATIO   = 0.2
SEED        = 42

EPOCHS      = 100
IMGSZ       = 320
BATCH       = 16
DEVICE      = 0
RUN_NAME    = "trash_model_mount"   # 実行ごとに変えると比較しやすい

IMAGE_EXTS  = {".jpg", ".jpeg", ".png"}


def is_already_split():
    """dataset/images/train と val が両方あり、画像が入っているか"""
    train_dir = SRC_IMAGES / "train"
    val_dir   = SRC_IMAGES / "val"
    if not (train_dir.is_dir() and val_dir.is_dir()):
        return False
    train_imgs = [p for p in train_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    val_imgs   = [p for p in val_dir.iterdir()   if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return len(train_imgs) > 0 and len(val_imgs) > 0


def write_dataset_yaml():
    """dataset.yaml を絶対パスで生成する。"""
    DATA_YAML.write_text(
        f"path: {SPLIT_ROOT.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 2\n"
        f"names:\n  0: can\n  1: pet_bottle\n",
        encoding="utf-8",
    )
    print(f"[YAML] {DATA_YAML} を生成しました")


def clip_labels():
    """YOLO形式ラベルの座標を [0,1] にクリップする。壊れたラベル対策。
    分割済みなら labels/train と labels/val を、未分割なら labels/ 直下を走査する。"""
    if is_already_split():
        targets = list((SRC_LABELS / "train").glob("*.txt")) + list((SRC_LABELS / "val").glob("*.txt"))
    else:
        targets = list(SRC_LABELS.glob("*.txt"))

    fixed = 0
    for txt in targets:
        lines = txt.read_text(encoding="utf-8").strip().splitlines()
        new_lines, changed = [], False
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                continue
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                x = min(max(x, 0.0), 1.0)
                y = min(max(y, 0.0), 1.0)
                w = min(max(w, 0.0), 1.0)
                h = min(max(h, 0.0), 1.0)
                changed = True
            if w > 0 and h > 0:
                new_lines.append(f"{parts[0]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        if changed:
            txt.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            fixed += 1
    if fixed:
        print(f"[CLIP] {fixed} 件のラベルを修正しました")
    return fixed


def split_dataset():
    """扁平な dataset/images を train/val にランダム分割する。既存の train/val はクリアして作り直す。"""
    random.seed(SEED)
    flat_imgs = [p for p in SRC_IMAGES.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not flat_imgs:
        raise FileNotFoundError(
            f"分割対象の画像がありません: {SRC_IMAGES}（train/val 直下以外）"
        )
    random.shuffle(flat_imgs)
    n_val = max(1, int(len(flat_imgs) * VAL_RATIO))
    val_imgs   = flat_imgs[:n_val]
    train_imgs = flat_imgs[n_val:]

    # 既存の train/val をクリア
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        d = SPLIT_ROOT / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0, "background": 0}
    for split_name, files in [("train", train_imgs), ("val", val_imgs)]:
        for img in files:
            shutil.copy2(img, SRC_IMAGES / split_name / img.name)
            lbl = SRC_LABELS / (img.stem + ".txt")
            dst = SRC_LABELS / split_name / (img.stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, dst)
            else:
                dst.touch()
                stats["background"] += 1
            stats[split_name] += 1

    print(f"[SPLIT] train={stats['train']}, val={stats['val']}, 背景扱い={stats['background']}")
    return stats


def train_and_export():
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        project=str(BASE / "runs" / "train"),
        name=RUN_NAME,
        exist_ok=True,
    )
    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"best.pt が見つかりません: {best_pt}")

    onnx_path = YOLO(str(best_pt)).export(
        format="onnx", imgsz=IMGSZ, dynamic=False, simplify=True
    )
    print(f"[EXPORT] {onnx_path}")
    return save_dir, Path(onnx_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-split", action="store_true",
                    help="未分割でも自動分割しない（既に分割済みの場合のみ有効）")
    ap.add_argument("--no-clip", action="store_true")
    args = ap.parse_args()

    # 1) 分割の判定
    if is_already_split():
        print("[INFO] dataset は既に train/val に分割済みです。分割をスキップします。")
    elif args.skip_split:
        raise RuntimeError(
            "未分割かつ --skip-split が指定されました。分割を実行するか、手動で分割してください。"
        )
    else:
        print("[INFO] dataset が未分割のため、自動分割を実行します。")
        split_dataset()

    # 2) dataset.yaml が無ければ生成
    if not DATA_YAML.exists():
        write_dataset_yaml()

    # 3) ラベルのクリップ（分割前・分割後の両対応）
    if not args.no_clip:
        clip_labels()

    # 4) キャッシュ削除
    for cache in SPLIT_ROOT.glob("labels/*/*.cache"):
        cache.unlink()
    for cache in SPLIT_ROOT.glob("labels/*.cache"):
        cache.unlink()

    # 5) 学習・エクスポート
    save_dir, onnx_path = train_and_export()

    (BASE / "train_meta.json").write_text(
        json.dumps({
            "save_dir": str(save_dir),
            "onnx_path": str(onnx_path),
            "imgsz": IMGSZ,
            "run_name": RUN_NAME,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[DONE] {save_dir}")


if __name__ == "__main__":
    main()