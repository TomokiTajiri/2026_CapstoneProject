#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_fixed.json の annotations を、対応する既存タスクにAPIで直接POSTする。
"""

import json
import sys
import urllib.parse
import re
from collections import defaultdict

import requests

# ============================================================
LABEL_STUDIO_URL = "http://localhost:8080"
API_TOKEN        = "58d47dec3bedd5181377cc357a99afba8c917307"   # Token <key> 方式
PROJECT_ID       = 1
INPUT_JSON       = "export_fixed.json"
# ============================================================

def extract_filename(image_url: str) -> str:
    """data.image のURLからファイル名だけを取り出す。"""
    if "?d=" in image_url:
        encoded = image_url.split("?d=", 1)[1]
    else:
        encoded = image_url
    decoded = urllib.parse.unquote(encoded)
    return re.split(r"[\\/]", decoded)[-1]


def _extract_items(data):
    """レスポンスからタスク配列だけを取り出す。dict/list/キー名差異に対応。"""
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("results", "tasks", "items"):
            v = data.get(key)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
    return []


def fetch_all_tasks(base_url: str, token: str, project_id: int):
    headers = {"Authorization": f"Token {token.strip()}"}
    url = f"{base_url}/api/tasks/"
    params = {"project": project_id, "page_size": 1000}
    tasks = []

    first = True
    while url:
        r = requests.get(url, headers=headers, params=params, timeout=60)
        if first:
            print(f"  [debug] HTTP {r.status_code}, len={len(r.content)}")
            first = False
        if r.status_code == 401:
            print("ERROR: Tokenが無効です。", file=sys.stderr)
            sys.exit(1)
        r.raise_for_status()

        data = r.json()
        items = _extract_items(data)
        if isinstance(data, dict) and not items:
            # 想定外の構造：原因調査用にキーを表示
            print(f"  [debug] 想定外レスポンスのキー: {list(data.keys())}",
                  file=sys.stderr)

        tasks.extend(items)

        if isinstance(data, dict) and data.get("next"):
            url = urllib.parse.urljoin(base_url, data["next"])
            params = None
        else:
            url = None

    return tasks


def clean_annotation(ann: dict) -> dict:
    """POST /annotations/ に不要なフィールドを除去する。"""
    ann = dict(ann)
    for key in (
        "id", "task", "project", "completed_by", "created_at", "updated_at",
        "draft_created_at", "lead_time", "prediction", "result_count",
        "unique_id", "import_id", "last_action", "bulk_created", "updated_by",
        "parent_prediction", "parent_annotation", "last_created_by",
    ):
        ann.pop(key, None)
    return ann


def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        export_tasks = json.load(f)

    print(f"エクスポートタスク数: {len(export_tasks)}")
    print("APIからタスク一覧を取得中...")
    api_tasks = fetch_all_tasks(LABEL_STUDIO_URL, API_TOKEN, PROJECT_ID)
    print(f"APIタスク数: {len(api_tasks)}")

    # ファイル名 → 新形式タスク（最小IDを採用）
    filename_to_task = {}
    for t in api_tasks:
        img = t.get("data", {}).get("image", "")
        fn = extract_filename(img)
        decoded = urllib.parse.unquote(img.split("?d=", 1)[1]) if "?d=" in img else urllib.parse.unquote(img)
        parts = re.split(r"[\\/]", decoded)
        is_new = any(p == "Images" and i + 2 == len(parts) for i, p in enumerate(parts))
        if not is_new:
            continue
        prev = filename_to_task.get(fn)
        # 最小IDの新形式タスクを採用
        if prev is None or t["id"] < prev["id"]:
            filename_to_task[fn] = t

    headers = {"Authorization": f"Token {API_TOKEN.strip()}", "Content-Type": "application/json"}

    ok, skipped, errors = 0, 0, []
    for task in export_tasks:
        fn = extract_filename(task.get("data", {}).get("image", ""))
        target = filename_to_task.get(fn)
        if not target:
            errors.append((fn, "API側に該当タスクなし")); continue

        task_id = target["id"]
        annotations = task.get("annotations") or []

        if not annotations:
            skipped += 1
            continue

        for ann in annotations:
            payload = clean_annotation(ann)
            url = f"{LABEL_STUDIO_URL}/api/tasks/{task_id}/annotations/"
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            if r.status_code in (200, 201):
                ok += 1
                print(f"  [ok] {fn} -> task {task_id} にアノテーション作成")   # 追加
            else:
                errors.append((fn, f"HTTP {r.status_code}: {r.text[:200]}"))

    print()
    print("=" * 60)
    print(f"アノテーション作成成功: {ok}")
    print(f"アノテーションなしでスキップ: {skipped}")
    print(f"エラー: {len(errors)}")
    for fn, msg in errors[:10]:
        print(f"  {fn}: {msg}")
    print("=" * 60)


if __name__ == "__main__":
    main()