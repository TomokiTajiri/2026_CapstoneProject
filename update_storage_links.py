"""
update_storage_links.py
io_storages_localfilesimportstoragelink の key をCSVの対応表で一括更新する（SQLite版）。
"""

import csv
import sqlite3
from pathlib import Path

DB_PATH = Path(r"C:\Users\tomok\AppData\Local\label-studio\label-studio\label_studio.sqlite3")   # 実際のパスに置き換え
CSV_PATH = Path("images_rename_log.csv")

# 1) CSVから old_name -> new_name の対応を作る
mapping = {}
with open(CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        mapping[Path(row["old_name"]).name] = Path(row["new_name"]).name

print(f"[INFO] 対応表: {len(mapping)} 件")

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# 2) リンクテーブルの全レコードを走査
cur.execute("SELECT id, task_id, key FROM io_storages_localfilesimportstoragelink")
rows = cur.fetchall()
print(f"[INFO] リンクレコード: {len(rows)} 件")

updated = 0
for link_id, task_id, key in rows:
    if not key:
        continue
    # パス区切りを保持してファイル名だけ抽出
    sep = "\\" if "\\" in key else "/"
    parts = key.split(sep)
    old_name = parts[-1]
    if old_name not in mapping:
        continue
    parts[-1] = mapping[old_name]
    new_key = sep.join(parts)

    cur.execute(
        "UPDATE io_storages_localfilesimportstoragelink SET key = ? WHERE id = ?",
        (new_key, link_id),
    )
    updated += 1
    if updated <= 10:
        print(f"  link_id={link_id}, task_id={task_id}: {old_name} -> {mapping[old_name]}")

conn.commit()
conn.close()
print(f"[DONE] updated={updated}")