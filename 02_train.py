"""
02_train.py
データ分割（増分対応・台帳管理） → YOLOv8n 学習 → ONNX エクスポート

動作:
  - 初回（train/val が空）: dataset/images 直下の画像を train/val にランダム分割
  - 2回目以降: 既存の train/val は変更せず、dataset/images 直下の
    新規画像だけを train/val に追加割当
  - 台帳 dataset/split_ledger.csv に filename / split / source / added_at を記録
  - flat のラベル（dataset/labels/*.txt）は分割先へ常に同期（flat が正）

使い方:
  py 02_train.py               # 台帳更新 + 新規画像の増分分割 + 学習
  py 02_train.py --skip-split  # 分割処理をスキップ（既に分割済みの前提）
  py 02_train.py --no-clip     # ラベルのクリップ処理をスキップ
"""

import argparse
import csv
import json
import random
import shutil
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

# ===== 設定 =====
BASE        = Path(__file__).resolve().parent
SRC_IMAGES  = BASE / "dataset" / "images"
SRC_LABELS  = BASE / "dataset" / "labels"
SPLIT_ROOT  = BASE / "dataset"
DATA_YAML   = SPLIT_ROOT / "dataset.yaml"
SPLIT_CSV   = SPLIT_ROOT / "split_ledger.csv"

VAL_RATIO   = 0.2
SEED        = 42

EPOCHS      = 100
IMGSZ       = 320
BATCH       = 16
DEVICE      = 0
RUN_NAME    = "trash_model_mount"   # 実行ごとに変えると比較しやすい

IMAGE_EXTS  = {".jpg", ".jpeg", ".png"}

# 新規バッチがこの枚数未満の場合は train に全部入れる（val に1〜2枚だけ入れて評価が暴れるのを防ぐ）
MIN_BATCH_FOR_VAL = 5


# ============================================================
# 台帳（split_ledger.csv）の読み書き
# ============================================================
def load_ledger():
    """既存台帳を filename キーの辞書で読み込む。"""
    if not SPLIT_CSV.exists():
        return {}
    with open(SPLIT_CSV, encoding="utf-8") as f:
        return {row["filename"]: row for row in csv.DictReader(f)}


def save_ledger(ledger):
    """filename でソートして書き出す。"""
    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "split", "source", "added_at"])
        w.writeheader()
        for key in sorted(ledger.keys()):
            w.writerow(ledger[key])


# ============================================================
# フォルダ操作
# ============================================================
def list_folder_images(folder):
    """フォルダ内の画像ファイル名集合を返す。存在しなければ空集合。"""
    if not folder.is_dir():
        return set()
    return {p.name for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS}


def ensure_dirs():
    """train/val の images/labels ディレクトリを保証する。"""
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (SPLIT_ROOT / sub).mkdir(parents=True, exist_ok=True)


def sync_label_and_copy(img, split_name):
    """画像を指定 split へコピーし、flat のラベルを split へ同期する。
    flat（dataset/labels/*.txt）が正であり、split 側は従属コピー。
    flat が無く split も無い場合は空ラベル（背景）を作る。"""
    dst_img = SRC_IMAGES / split_name / img.name
    if not dst_img.exists():
        shutil.copy2(img, dst_img)

    flat_lbl  = SRC_LABELS / (img.stem + ".txt")
    split_lbl = SRC_LABELS / split_name / (img.stem + ".txt")

    if flat_lbl.exists():
        shutil.copy2(flat_lbl, split_lbl)   # flat が正（上書き）
    elif not split_lbl.exists():
        split_lbl.touch()                    # 背景扱い


# ============================================================
# 分割ロジック
# ============================================================
def do_initial_split():
    """初回: dataset/images 直下を train/val にランダム分割し、台帳を返す。"""
    flat_imgs = [p for p in SRC_IMAGES.iterdir()
                 if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not flat_imgs:
        raise FileNotFoundError(f"分割対象の画像がありません: {SRC_IMAGES}")

    random.seed(SEED)
    random.shuffle(flat_imgs)
    n_val = max(1, int(len(flat_imgs) * VAL_RATIO))
    val_imgs   = flat_imgs[:n_val]
    train_imgs = flat_imgs[n_val:]

    now = datetime.now().isoformat(timespec="seconds")
    ledger = {}
    for img in train_imgs:
        sync_label_and_copy(img, "train")
        ledger[img.name] = {"filename": img.name, "split": "train",
                            "source": "initial", "added_at": now}
    for img in val_imgs:
        sync_label_and_copy(img, "val")
        ledger[img.name] = {"filename": img.name, "split": "val",
                            "source": "initial", "added_at": now}
    print(f"[SPLIT] 初回分割: train={len(train_imgs)}, val={len(val_imgs)}")
    return ledger


def do_incremental_split(ledger):
    """2回目以降: 既存の train/val を維持しつつ、新規画像だけを追加する。"""
    train_files = list_folder_images(SRC_IMAGES / "train")
    val_files   = list_folder_images(SRC_IMAGES / "val")
    known = train_files | val_files

    now = datetime.now().isoformat(timespec="seconds")

    # --- フォルダの実態を台帳に反映 ---
    recovered = 0
    for name in train_files:
        if name not in ledger:
            ledger[name] = {"filename": name, "split": "train",
                            "source": "recovered", "added_at": now}
            recovered += 1
        else:
            ledger[name]["split"] = "train"   # 手動移動があれば台帳を追従
    for name in val_files:
        if name not in ledger:
            ledger[name] = {"filename": name, "split": "val",
                            "source": "recovered", "added_at": now}
            recovered += 1
        else:
            ledger[name]["split"] = "val"
    if recovered:
        print(f"[RECOVER] 既存分割を台帳に補完: {recovered} 件")

    # --- 新規画像（直下にあり、train/val に居ないもの）---
    new_imgs = sorted([p for p in SRC_IMAGES.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                       and p.name not in known])

    if not new_imgs:
        print("[INFO] 新規画像はありません（既存の分割を維持）")
        return ledger

    print(f"[INFO] 新規画像 {len(new_imgs)} 枚を増分分割します")
    random.seed(SEED)
    random.shuffle(new_imgs)

    if len(new_imgs) < MIN_BATCH_FOR_VAL:
        n_val_new = 0
    else:
        n_val_new = max(1, int(len(new_imgs) * VAL_RATIO))

    added_train = added_val = 0
    for i, img in enumerate(new_imgs):
        split_name = "val" if i < n_val_new else "train"
        sync_label_and_copy(img, split_name)
        ledger[img.name] = {"filename": img.name, "split": split_name,
                            "source": "auto_new", "added_at": now}
        if split_name == "train":
            added_train += 1
        else:
            added_val += 1
    print(f"[ADD] 増分割当: train += {added_train}, val += {added_val}")
    return ledger


def ensure_split():
    """初回/増分を自動判別し、台帳を保存する。"""
    ensure_dirs()
    train_files = list_folder_images(SRC_IMAGES / "train")
    val_files   = list_folder_images(SRC_IMAGES / "val")

    if not train_files and not val_files:
        ledger = do_initial_split()
    else:
        ledger = load_ledger()
        ledger = do_incremental_split(ledger)

    save_ledger(ledger)

    final_train = len(list_folder_images(SRC_IMAGES / "train"))
    final_val   = len(list_folder_images(SRC_IMAGES / "val"))
    print(f"[LEDGER] {SPLIT_CSV}（全 {len(ledger)} 件）")
    print(f"[STATUS] train={final_train}, val={final_val}, 合計={final_train + final_val}")


# ============================================================
# 付随処理
# ============================================================
def write_dataset_yaml():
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
    """YOLO形式ラベルの座標を [0,1] にクリップする。split 側が対象。"""
    fixed = 0
    targets = list((SRC_LABELS / "train").glob("*.txt")) + \
              list((SRC_LABELS / "val").glob("*.txt"))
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
                    help="分割処理をスキップ（既に分割済みの前提）")
    ap.add_argument("--no-clip", action="store_true")
    args = ap.parse_args()

    if args.skip_split:
        if not (list_folder_images(SRC_IMAGES / "train")
                and list_folder_images(SRC_IMAGES / "val")):
            raise RuntimeError(
                "train/val が未分割です。--skip-split を外して実行してください。"
            )
        print("[INFO] --skip-split: 分割処理をスキップします")
    else:
        ensure_split()

    if not DATA_YAML.exists():
        write_dataset_yaml()

    if not args.no_clip:
        clip_labels()

    # キャッシュ削除
    for cache in SPLIT_ROOT.glob("labels/*/*.cache"):
        cache.unlink()
    for cache in SPLIT_ROOT.glob("labels/*.cache"):
        cache.unlink()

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