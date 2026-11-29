"""
prepare_holdout.py
学習に一切使っていない画像を ../Images から N枚 選び、holdout_test/images にコピーする。

- dataset/images/train と val にあるファイル名（stem）は除外
- 新しい日付のファイルから優先的に選ぶ
"""

import shutil
from pathlib import Path

BASE       = Path(__file__).resolve().parent
IMAGES     = BASE.parent / "Images"
TRAIN_DIR  = BASE / "dataset" / "images" / "train"
VAL_DIR    = BASE / "dataset" / "images" / "val"
OUT_DIR    = BASE / "holdout_test" / "images"
N_PICK     = 10
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

OUT_DIR.mkdir(parents=True, exist_ok=True)

# 学習・検証に使ったファイル名（拡張子除く）を収集
used_stems = set()
for d in (TRAIN_DIR, VAL_DIR):
    if d.exists():
        for p in d.iterdir():
            if p.suffix.lower() in IMAGE_EXTS:
                used_stems.add(p.stem)
print(f"[INFO] 学習・検証で使用済み: {len(used_stems)} 枚")

# ../Images から未使用の画像を抽出し、新しい順に並べる
candidates = [
    p for p in IMAGES.iterdir()
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.stem not in used_stems
]
candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
print(f"[INFO] 未使用の候補: {len(candidates)} 枚")

if not candidates:
    print("[ERROR] 未使用の画像がありません。新しく撮影した画像を ../Images に追加してください。")
    raise SystemExit(1)

picks = candidates[:N_PICK]
for p in picks:
    shutil.copy2(p, OUT_DIR / p.name)
    print(f"  copy: {p.name}")

print(f"[DONE] {len(picks)} 枚を {OUT_DIR} にコピーしました")