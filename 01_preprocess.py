"""
01_preprocess.py
撮影画像ファイル名の整理（アノテーション前の事前処理）

やること:
  ../Images 内の画像を YYYYMMDD_連番_英数4文字 にリネームする。
  - ファイル名の日付が MIN_VALID_YEAR (2026) 以降ならそれを採用
  - それ以外 (1970, 2025以前など) は mtime から日付を取る
  - mtime も無効 (1970, 負値, 範囲外) なら 20000101 に退避
  - 既に YYYYMMDD_連番_英数4 で「年が正しい」ファイルはスキップ
  - 前バージョンで 1970... に化けたファイルは修復対象として再処理
    （サフィックスは保持し、連番だけ振り直す）

使い方:
  py 01_preprocess.py           # 実行
  py 01_preprocess.py --dry-run # 確認だけ
"""

import argparse
import csv
import random
import re
import string
from datetime import datetime
from pathlib import Path

# ===== 設定 =====
BASE       = Path(__file__).resolve().parent
SOURCE_DIR = BASE.parent / "Images"          # ../Images
LOG_CSV    = BASE / "images_rename_log.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALNUM      = string.ascii_lowercase + string.digits
RANDOM_LEN = 4

MIN_VALID_YEAR = 2026                        # これより前の年は「おかしい」と判定
FALLBACK_YMD   = "20000101"                  # 日付がどうしても取れないときの退避値

# 自前で付けた名前: YYYYMMDD_連番_英数4
RENAMED_RE = re.compile(r"^(\d{8})_(\d{3,})_([a-z0-9]{4})$")

# 元ファイル名から日時を拾うパターン（HUSKYLENS, スマホ, デジカメ等）
DATE_PATTERNS = [
    re.compile(r"^(\d{8})_(\d{6})$"),
    re.compile(r"^IMG_(\d{8})_(\d{6})$"),
    re.compile(r"^PXL_(\d{8})_(\d{6})"),
    re.compile(r"^DSC_(\d{8})_(\d{6})"),
]


def guess_datetime(path):
    """(YYYYMMDD, HHMMSS, 推定元) を返す。

    優先順位:
      1) ファイル名の日付が MIN_VALID_YEAR 以降 → 採用
      2) mtime が MIN_VALID_YEAR 以降           → 採用
      3) どちらもダメ                          → FALLBACK_YMD (20000101)
    """
    stem = path.stem
    for pat in DATE_PATTERNS:
        m = pat.match(stem)
        if m:
            ymd, hms = m.group(1), m.group(2)
            if int(ymd[:4]) >= MIN_VALID_YEAR:
                return ymd, hms, "filename"
            break  # 1970などおかしな日付は採用せず、mtime判定へ

    try:
        st = path.stat()
        mt = datetime.fromtimestamp(st.st_mtime)
        if mt.year >= MIN_VALID_YEAR:
            return mt.strftime("%Y%m%d"), mt.strftime("%H%M%S"), "mtime"
        return FALLBACK_YMD, "000000", "fallback_old_mtime"
    except (OSError, OverflowError, ValueError):
        return FALLBACK_YMD, "000000", "fallback_error"


def needs_repair(p):
    """RENAMED_RE 形式だが年が MIN_VALID_YEAR 未満 → 修復対象。
    ただし、mtimeからも有効な日付が取れない場合は修復不能として除外。"""
    m = RENAMED_RE.match(p.stem)
    if not m:
        return False
    if int(m.group(1)[:4]) >= MIN_VALID_YEAR:
        return False
    # 新しい日付が取得できる場合のみ修復対象
    ymd, _, src = guess_datetime(p)
    return src in ("filename", "mtime")


def make_random_suffix(used):
    while True:
        s = "".join(random.choices(ALNUM, k=RANDOM_LEN))
        if s not in used:
            used.add(s)
            return s


def load_existing_records(csv_path):
    """既存CSVを new_name キーの辞書で読む。new_name は現在のディスク上の名前。"""
    if not csv_path.exists():
        return {}
    with open(csv_path, encoding="utf-8") as f:
        return {row["new_name"]: row for row in csv.DictReader(f)}
    
    
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not SOURCE_DIR.exists():
        print(f"[ERROR] フォルダがありません: {SOURCE_DIR}")
        return

    images = [p for p in SOURCE_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    print(f"[INFO] Images 内の画像: {len(images)} 枚")

    # 既存CSVを new_name キーで読み込み
    existing = load_existing_records(LOG_CSV)
    print(f"[INFO] 既存CSVレコード: {len(existing)} 件")

    # 使用済みサフィックス・日付ごとの最大連番
    existing_serial = {}
    used_suffix = set()
    for p in images:
        m = RENAMED_RE.match(p.stem)
        if m:
            used_suffix.add(m.group(3))
            if not needs_repair(p):
                d, n = m.group(1), int(m.group(2))
                existing_serial[d] = max(existing_serial.get(d, 0), n)

    # 処理対象
    todo = [p for p in images if not RENAMED_RE.match(p.stem) or needs_repair(p)]
    n_repair = sum(1 for p in todo if needs_repair(p))
    print(f"[INFO] 今回リネーム対象: {len(todo)} 枚（うち修復: {n_repair} 枚）")

    # 日付ごとにグループ化
    groups = {}
    for p in todo:
        ymd, hms, src = guess_datetime(p)
        keep_suffix = None
        if needs_repair(p):
            keep_suffix = RENAMED_RE.match(p.stem).group(3)
            src = "repair"
        groups.setdefault(ymd, []).append((hms, p, src, keep_suffix))

    # 連番付与
    records = []
    for ymd in sorted(groups.keys()):
        items = sorted(groups[ymd], key=lambda x: (x[0], x[1].name))
        start = existing_serial.get(ymd, 0) + 1
        for i, (hms, path, src, keep_suffix) in enumerate(items):
            serial = start + i
            if keep_suffix:
                suf = keep_suffix
                used_suffix.add(suf)
            else:
                suf = make_random_suffix(used_suffix)
            new_stem = f"{ymd}_{serial:03d}_{suf}"
            new_path = path.with_name(new_stem + path.suffix)
            records.append({
                "old_name": path.name,
                "new_name": new_path.name,
                "date_source": src,
                "original_stem": path.stem,
            })

    if args.dry_run:
        print("[DRY-RUN] 先頭20件:")
        for r in records[:20]:
            print(f"  {r['old_name']}  ->  {r['new_name']}")
        if len(records) > 20:
            print(f"  ... 他 {len(records)-20} 件")
        return

    # リネーム実行 ＆ CSVマージ
    skipped = []
    for r in records:
        src = SOURCE_DIR / r["old_name"]
        dst = SOURCE_DIR / r["new_name"]
        if dst.exists():
            skipped.append(r)
            continue
        src.rename(dst)

        prev = existing.pop(r["old_name"], None)
        if prev is not None:
            # 修復: 前回レコードの old_name / original_stem を引き継ぐ
            merged = prev.copy()
            merged["new_name"] = r["new_name"]
            merged["date_source"] = r["date_source"]
            existing[r["new_name"]] = merged
        else:
            existing[r["new_name"]] = r

    # 孤児レコード救済：リネーム後のディスクにあり、CSVにないファイル
    disk_after = [p for p in SOURCE_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    recovered = 0
    for p in disk_after:
        if RENAMED_RE.match(p.stem) and p.name not in existing:
            existing[p.name] = {
                "old_name": p.name,       # 元の名前は不明
                "new_name": p.name,
                "date_source": "recovered",
                "original_stem": "",
            }
            recovered += 1
    if recovered:
        print(f"[INFO] 孤児レコードを救済: {recovered} 件（旧CSVに記録なし）")

    # 書き出し（new_name でソート）
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["old_name", "new_name", "date_source", "original_stem"])
        w.writeheader()
        for key in sorted(existing.keys()):
            w.writerow(existing[key])

    # 集計
    n_filename = sum(1 for r in records if r["date_source"] == "filename")
    n_mtime    = sum(1 for r in records if r["date_source"] == "mtime")
    n_repair   = sum(1 for r in records if r["date_source"] == "repair")
    n_fallback = sum(1 for r in records if r["date_source"].startswith("fallback"))

    print(f"[DONE] {len(records)} 件をリネームしました")
    print(f"       ファイル名から採用: {n_filename}")
    print(f"       mtimeから採用     : {n_mtime}")
    print(f"       1970等の修復      : {n_repair}")
    if n_fallback:
        print(f"[WARN] {n_fallback} 件は mtime も無効のため {FALLBACK_YMD} に退避")
    if skipped:
        print(f"[WARN] {len(skipped)} 件はリネーム先が既存のためスキップ")
    print(f"       対応表: {LOG_CSV}（全 {len(existing)} 件）")


if __name__ == "__main__":
    main()