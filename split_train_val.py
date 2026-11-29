"""
split_train_val.py
dataset/images/ と dataset/labels/ を train/val に振り分ける。

- 既定はランダム80/20分割（SEED固定）
- --session-prefix を指定すると、ファイル名の先頭（例: 20261128）ごとに
  まとめてtrain/valに振り分ける（データリーク防止）
"""

import argparse
import random
import shutil
from pathlib import Path

BASE      = Path(__file__).resolve().parent
IMG_DIR   = BASE / "dataset" / "images"
LBL_DIR   = BASE / "dataset" / "labels"
OUT_IMG   = BASE / "dataset" / "images"
OUT_LBL   = BASE / "dataset" / "labels"

VAL_RATIO = 0.2
SEED      = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-prefix", action="store_true",
                    help="ファイル名の先頭8文字（YYYYMMDD）単位で分割する")
    args = ap.parse_args()

    # フラットな画像・ラベルを取得（train/valサブフォルダは除外）
    imgs = [p for p in IMG_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not imgs:
        print("[ERROR] dataset/images/ に画像がありません")
        return

    random.seed(SEED)

    if args.session_prefix:
        # ファイル名の先頭8文字（YYYYMMDD）でグループ化
        groups = {}
        for p in imgs:
            key = p.stem[:8] if len(p.stem) >= 8 else "unknown"
            groups.setdefault(key, []).append(p)
        keys = sorted(groups.keys())
        random.shuffle(keys)
        n_val = max(1, int(len(keys) * VAL_RATIO))
        val_keys = set(keys[:n_val])
        val_imgs = [p for k in val_keys for p in groups[k]]
        train_imgs = [p for k in groups if k not in val_keys for p in groups[k]]
        print(f"[INFO] セッション単位分割: train={len(train_imgs)}, val={len(val_imgs)}")
    else:
        random.shuffle(imgs)
        n_val = max(1, int(len(imgs) * VAL_RATIO))
        val_imgs = imgs[:n_val]
        train_imgs = imgs[n_val:]
        print(f"[INFO] ランダム分割: train={len(train_imgs)}, val={len(val_imgs)}")

    # 出力先を作成
    for split in ("train", "val"):
        (OUT_IMG / split).mkdir(parents=True, exist_ok=True)
        (OUT_LBL / split).mkdir(parents=True, exist_ok=True)

    def copy_pair(img, split):
        shutil.copy2(img, OUT_IMG / split / img.name)
        lbl = LBL_DIR / (img.stem + ".txt")
        dst = OUT_LBL / split / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, dst)
        else:
            dst.touch()   # 背景画像用の空ラベル

    for img in train_imgs:
        copy_pair(img, "train")
    for img in val_imgs:
        copy_pair(img, "val")

    print("[DONE] dataset/images/train, val と dataset/labels/train, val を作成しました")


if __name__ == "__main__":
    main()