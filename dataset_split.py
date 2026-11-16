import os
import random
import shutil
from pathlib import Path

# ===== 設定 =====
SRC_IMAGES = Path("./dataset/images")   # 既存の画像フォルダ
SRC_LABELS = Path("./dataset/labels")   # 既存のラベルフォルダ
# SRC_IMAGES = Path("./dataset/train/images")   # 既存の画像フォルダ
# SRC_LABELS = Path("./dataset/train/labels")   # 既存のラベルフォルダ
DST_ROOT   = Path("./dataset_split")          # 出力先
VAL_RATIO  = 0.2                              # 20%をvalに
SEED       = 42                               # 再現性のため固定

random.seed(SEED)

# 画像とラベルのペアを取得（拡張子違いに注意）
image_files = sorted([f for f in os.listdir(SRC_IMAGES) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

# シャッフルして分割
random.shuffle(image_files)
n_val = max(1, int(len(image_files) * VAL_RATIO))
val_files = set(image_files[:n_val])
train_files = set(image_files[n_val:])

print(f"Total: {len(image_files)}, Train: {len(train_files)}, Val: {len(val_files)}")

# ディレクトリ作成
for split in ["train", "val"]:
    (DST_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
    (DST_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

# コピー
for split, files in [("train", train_files), ("val", val_files)]:
    for img in files:
        # 画像をコピー
        shutil.copy(SRC_IMAGES / img, DST_ROOT / "images" / split / img)
        # 対応するラベルをコピー（ファイル名のstemが同じ.txt）
        label_name = Path(img).stem + ".txt"
        label_path = SRC_LABELS / label_name
        if label_path.exists():
            shutil.copy(label_path, DST_ROOT / "labels" / split / label_name)
        else:
            print(f"[WARN] Label not found: {label_name}")

print("Done.")