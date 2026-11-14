#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Label Studio エクスポートJSONのタスクIDを、
APIで取得した「修正後パス」のタスクIDに置き換えるスクリプト。
Legacy Token (Authorization: Token <key>) 方式。
"""

import json
import re
import sys
import urllib.parse
from collections import defaultdict
from urllib.parse import urljoin

import requests

# ============================================================
# 設定
# ============================================================
LABEL_STUDIO_URL = "http://localhost:8080"
API_TOKEN        = "58d47dec3bedd5181377cc357a99afba8c917307"   # Account & Settings > Legacy Token
PROJECT_ID       = 1

INPUT_JSON  = "project-1-at-2026-11-14-18-44-3b2ee4da.json"
OUTPUT_JSON = "export_fixed.json"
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
    """レスポンスからタスク配列を取り出す。dict/list/キー名差異に対応。"""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # よくあるキーを順に試す
        for key in ("results", "tasks", "items"):
            v = data.get(key)
            if isinstance(v, list):
                return v
    return []

def is_new_style_path(image_url: str) -> bool:
    """新形式(Images の直後にファイル名)かどうかを判定する。
    旧形式: .../Images/can/IMG_xxx.jpg  → False
    新形式: .../Images/IMG_xxx.jpg      → True
    """
    if "?d=" in image_url:
        encoded = image_url.split("?d=", 1)[1]
    else:
        encoded = image_url
    decoded = urllib.parse.unquote(encoded)
    parts = re.split(r"[\\/]", decoded)
    # 'Images' のインデックスを探し、その直後が末尾(=ファイル名)か判定
    for i, p in enumerate(parts):
        if p == "Images":
            return i + 2 == len(parts)
    return False


def fetch_all_tasks(base_url: str, token: str, project_id: int):
    """プロジェクト内の全タスクをページネーション対応で取得する。"""
    token = token.strip()
    headers = {"Authorization": f"Token {token}"}
    url = f"{base_url}/api/tasks/"
    params = {"project": project_id, "page_size": 1000}
    all_tasks = []

    first = True
    while url:
        resp = requests.get(url, headers=headers, params=params, timeout=60)

        if first:
            print(f"  [debug] HTTP {resp.status_code}, Content-Length={len(resp.content)}")
            first = False

        if resp.status_code == 401:
            print("ERROR: Legacy Token が無効です。", file=sys.stderr)
            print("  Account & Settings > Legacy Token を再確認してください。", file=sys.stderr)
            sys.exit(1)
        resp.raise_for_status()

        data = resp.json()
        items = _extract_items(data)
        if isinstance(data, dict) and not items:
            print(f"  [debug] レスポンスのキー: {list(data.keys())}", file=sys.stderr)

        all_tasks.extend(items)

        if isinstance(data, dict) and data.get("next"):
            url = urljoin(base_url, data["next"])
            params = None
        else:
            url = None

    return all_tasks


def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        export_tasks = json.load(f)
    print(f"エクスポートJSONのタスク数: {len(export_tasks)}")

    print("APIからタスク一覧を取得中...")
    api_tasks = fetch_all_tasks(LABEL_STUDIO_URL, API_TOKEN, PROJECT_ID)
    print(f"APIから取得したタスク数: {len(api_tasks)}")

    # ファイル名 -> タスク のマップ
    filename_to_tasks = defaultdict(list)
    for t in api_tasks:
        img = t.get("data", {}).get("image")
        if not img:
            continue
        filename_to_tasks[extract_filename(img)].append(t)

    duplicates = {fn: ts for fn, ts in filename_to_tasks.items() if len(ts) > 1}
    if duplicates:
        print(f"WARNING: 同名ファイルが複数タスクに存在します: {len(duplicates)}件")
        for fn, ts in list(duplicates.items())[:5]:
            print(f"  {fn}: task IDs = {[t['id'] for t in ts]}")

    matched = 0
    unmatched = []
    used_new_ids = set()

    for task in export_tasks:
        old_url = task.get("data", {}).get("image", "")
        fn = extract_filename(old_url)

        candidates = filename_to_tasks.get(fn, [])
        if not candidates:
            unmatched.append((task.get("id"), fn, old_url))
            continue

        if len(candidates) > 1:
            # 新形式パス(Images直下)を優先
            new_style = [c for c in candidates
                         if is_new_style_path(c["data"]["image"])]
            if new_style:
                candidates = new_style
            else:
                print(f"WARNING: {fn} は新形式候補なし。最初を使用します。")

        api_task = candidates[0]
        new_id  = api_task["id"]
        new_url = api_task["data"]["image"]

        task["id"] = new_id
        task["data"]["image"] = new_url

        for ann in task.get("annotations", []):
            ann["task"] = new_id
            ann.pop("completed_by", None)   # ユーザーID不一致エラー回避
        for pred in task.get("predictions", []):
            pred["task"] = new_id

        task.pop("inner_id", None)
        used_new_ids.add(new_id)
        matched += 1

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(export_tasks, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 60)
    print(f"マッチ成功: {matched} / {len(export_tasks)}")
    print(f"マッチ失敗: {len(unmatched)}")
    if unmatched:
        print("マッチしなかったタスク（先頭10件）:")
        for old_id, fn, url in unmatched[:10]:
            print(f"  old_id={old_id}, file={fn}")
            print(f"    url={url}")
    print(f"出力ファイル: {OUTPUT_JSON}")
    print("=" * 60)

    unused = set(t["id"] for t in api_tasks) - used_new_ids
    print(f"API側で今回は使われなかったタスク数: {len(unused)}")


if __name__ == "__main__":
    main()