import sqlite3

DB = r"C:\Users\tomok\AppData\Local\label-studio\label-studio\label_studio - コピー (2).sqlite3"   # 実際のパスに置き換え
conn = sqlite3.connect(DB)
cur = conn.cursor()

# カラム名を確認
cur.execute("PRAGMA table_info(task)")
for col in cur.fetchall():
    print(col)

# 先頭5件の storage_filename を確認
cur.execute("SELECT id, storage_filename FROM task LIMIT 5")
for row in cur.fetchall():
    print(row)

conn.close()