"""
fix_rename_csv.py
images_rename_log.csv の old_name を、dataset_split 内の旧ファイル名で復元する。

前提:
  - ../Images               : リネーム後のファイル（new_name）
  - ./dataset_split/images  : リネーム前のファイル（old_name の正解）
  - ./images_rename_log.csv : new_name は正しいが old_name が壊れている/欠けている

出力:
  - images_rename_log_fixed.csv （元CSVは images_rename_log_backup.csv に退避）
"""

import csv
import hashlib
import shutil
from pathlib import Path

BASE       = Path(__file__).resolve().parent
IMAGES     = BASE.parent / "Images"
SPLIT_ROOT = BASE / "dataset_split"
CSV_PATH   = BASE / "images_rename_log.csv"
CSV_BACKUP = BASE / "images_rename_log_backup.csv"
CSV_OUT    = BASE / "images_rename_log_fixed.csv"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
CHUNK      = 65536


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_hashes(root):
    """{hash: ファイル名} を返す。重複ハッシュは最初の1件を採用。"""
    table = {}
    if not root.exists():
        return table
    for p in root.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            h = file_hash(p)
            table.setdefault(h, p.name)
    return table


def main():
    # 0) バックアップ
    if CSV_PATH.exists():
        shutil.copy2(CSV_PATH, CSV_BACKUP)
        print(f"[BACKUP] {CSV_BACKUP}")

    # 1) ハッシュ表を作る
    images_hash = collect_hashes(IMAGES)
    split_hash = {}
    for split in ("train", "val"):
        d = SPLIT_ROOT / "images" / split
        part = collect_hashes(d)
        for h, name in part.items():
            split_hash.setdefault(h, name)  # train/val で衝突しない前提
    print(f"[HASH] Images: {len(images_hash)} / dataset_split: {len(split_hash)}")

    # 2) 既存CSVを読む
    rows = []
    if CSV_PATH.exists():
        with open(CSV_PATH, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    row_by_new = {r["new_name"]: r for r in rows}
    print(f"[CSV ] 既存レコード: {len(row_by_new)}")

    # 3) old_name をハッシュで復元
    updated = 0
    unmatched = []
    for new_name, row in row_by_new.items():
        new_path = IMAGES / new_name
        if not new_path.exists():
            unmatched.append(new_name)
            continue
        h = file_hash(new_path)
        old_name = split_hash.get(h)
        if old_name:
            if row["old_name"] != old_name:
                row["old_name"] = old_name
                row["original_stem"] = Path(old_name).stem
                row["date_source"] = "hash_matched"
                updated += 1
        else:
            unmatched.append(new_name)

    # 4) CSVに欠けているペアを追加（dataset_splitにあるがCSVにない）
    added = 0
    known_old = {r["old_name"] for r in row_by_new.values()}
    for h, old_name in split_hash.items():
        if old_name in known_old:
            continue
        new_name = images_hash.get(h)
        if new_name and new_name not in row_by_new:
            row_by_new[new_name] = {
                "old_name": old_name,
                "new_name": new_name,
                "date_source": "hash_added",
                "original_stem": Path(old_name).stem,
            }
            added += 1

    # 5) 書き出し
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["old_name", "new_name", "date_source", "original_stem"]
        )
        w.writeheader()
        for row in sorted(row_by_new.values(), key=lambda r: r["new_name"]):
            w.writerow(row)

    print(f"[DONE] updated: {updated} / added: {added} / unmatched: {len(unmatched)}")
    if unmatched:
        print("[WARN] Images に存在しない、またはハッシュ未一致の new_name (先頭10件):")
        for n in unmatched[:10]:
            print(f"   {n}")
    print(f"[OUT ] {CSV_OUT}")


if __name__ == "__main__":
    main()