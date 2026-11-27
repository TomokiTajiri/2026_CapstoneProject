"""
update_ls_paths.py
Label Studioのタスクの data.image をCSVの対応表で一括更新する。
Local Files Storage (/data/local-files/?d=...) のURLエンコードに対応。
"""

import csv
from pathlib import Path
from urllib.parse import unquote, quote

from label_studio_sdk import LabelStudio

# ===== 設定 =====
LABEL_STUDIO_URL = "http://localhost:8080"   # 末尾スラッシュなし
LABEL_STUDIO_API_KEY = "58d47dec3bedd5181377cc357a99afba8c917307"
PROJECT_ID = 1
CSV_PATH = Path("images_rename_log.csv")

# 1) 対応表（ファイル名のみでマッチング）
mapping = {}
with open(CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        mapping[Path(row["old_name"]).name] = Path(row["new_name"]).name

print(f"[INFO] 対応表: {len(mapping)} 件")

# 2) 接続（最小コードで事前確認済みのトークンを使用）
client = LabelStudio(base_url=LABEL_STUDIO_URL, api_key=LABEL_STUDIO_API_KEY)
print("[INFO] 接続OK:", client.users.whoami().username)

# 3) Local Files URLのファイル名を差し替える関数
def replace_filename_in_url(url: str, mapping: dict) -> str | None:
    if "?d=" not in url:
        return None
    prefix, encoded_path = url.split("?d=", 1)
    decoded_path = unquote(encoded_path)                 # %5C → \ にデコード
    sep = "\\" if "\\" in decoded_path else "/"
    parts = decoded_path.split(sep)
    old_name = parts[-1]
    if old_name not in mapping:
        return None
    parts[-1] = mapping[old_name]
    new_decoded = sep.join(parts)
    new_encoded = quote(new_decoded, safe="")            # 再エンコード
    return f"{prefix}?d={new_encoded}"

# 4) タスクを1件ずつ更新
updated, skipped, not_found = 0, 0, 0
for task in client.tasks.list(project=PROJECT_ID):
    image_url = task.data.get("image", "")
    new_url = replace_filename_in_url(image_url, mapping)

    if new_url is None:
        not_found += 1
        continue
    if new_url == image_url:
        skipped += 1
        continue

    # SDKのシグネチャに合わせて呼び出し（バージョンによって引数名が異なる）
    try:
        client.tasks.update(task.id, data={"image": new_url})
    except TypeError:
        # 古いSDK向けフォールバック
        client.tasks.update(id=task.id, data={"image": new_url})

    updated += 1
    if updated <= 5:   # 最初の5件だけログ表示
        print(f"  {task.id}: -> {Path(unquote(new_url.split('?d=')[1])).name}")

print(f"[DONE] updated={updated}, skipped={skipped}, not_found={not_found}")