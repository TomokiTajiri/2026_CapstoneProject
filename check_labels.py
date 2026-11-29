"""
check_labels.py
再アノテーション後のラベルを一括検証する。
- 5列形式（class x_center y_center width height）か
- クラスIDが 0/1 のみか
- 座標が [0,1] に収まっているか
- images と labels のファイル名（stem）が一致しているか
"""

from pathlib import Path

BASE       = Path(__file__).resolve().parent
IMG_DIR    = BASE / "dataset" / "images"
LBL_DIR    = BASE / "dataset" / "labels"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
CLASS_IDS  = {"0", "1"}   # dataset.yaml の names と一致させる

imgs = {p.stem for p in IMG_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS}
lbls = {p.stem for p in LBL_DIR.glob("*.txt")}

print(f"[INFO] images: {len(imgs)}, labels: {len(lbls)}")
print(f"[INFO] 画像だけある（ラベルなし＝背景扱い）: {len(imgs - lbls)}")
print(f"[INFO] ラベルだけある（画像なし＝エラー）  : {len(lbls - imgs)}")

errors = {"format": [], "class": [], "coord": [], "empty": []}
for txt in LBL_DIR.glob("*.txt"):
    lines = txt.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        errors["empty"].append(txt.name)
        continue
    for i, line in enumerate(lines, 1):
        parts = line.split()
        if len(parts) != 5:
            errors["format"].append(f"{txt.name}:{i} (列数={len(parts)})")
            continue
        if parts[0] not in CLASS_IDS:
            errors["class"].append(f"{txt.name}:{i} (class={parts[0]})")
        try:
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors["format"].append(f"{txt.name}:{i} (数値変換不可)")
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
            errors["coord"].append(f"{txt.name}:{i} ({x},{y},{w},{h})")

print("\n===== 検証結果 =====")
for k, v in errors.items():
    label = {"format":"形式エラー(5列でない)", "class":"クラスID異常",
             "coord":"座標範囲外", "empty":"空ラベル(背景扱い)"}[k]
    print(f"{label}: {len(v)} 件")
    for e in v[:5]:
        print(f"   {e}")
    if len(v) > 5:
        print(f"   ... 他 {len(v)-5} 件")