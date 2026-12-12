"""
03_postprocess.py
学習後の後処理（モデル出力後の事後処理）

やること:
  1) train_meta.json を読み込み、best.pt で val を再評価
  2) 実行環境・データセット・モデル・精度（クラス別含む）を収集
  3) metrics.txt / metrics.json / deploy_manifest.json に記録
  4) 実行ログを deployment/run_log_*.txt に保存
  5) best.onnx を deployment/ にコピー
  6) onnx2kmodel が使えれば実行し model.zip を生成（stdout/stderrも記録）
  7) CalVerモデル名（STCvYYMMDD[.MICRO]）をサジェスト
  8) 次の手順（HUSKYLENSへのインストール）を表示
"""

import csv
import json
import logging
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

# ===== パス設定 =====
BASE        = Path(__file__).resolve().parent
DEPLOY_DIR  = BASE / "deployment"
DATA_YAML   = BASE / "dataset" / "dataset.yaml"
SPLIT_CSV   = BASE / "dataset" / "split_ledger.csv"
IMG_DIR     = BASE / "dataset" / "images"
LBL_DIR     = BASE / "dataset" / "labels"
TRAIN_META  = BASE / "train_meta.json"
IMAGE_EXTS  = {".jpg", ".jpeg", ".png"}

# CalVer のプレフィックス（"STCv" + YYMMDD[.MICRO]）
CALVER_PREFIX = "STCv"

log = logging.getLogger("postprocess")


# ============================================================
# ログ設定: ファイル + コンソールの両方に出す
# ============================================================
def setup_logging():
    DEPLOY_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = DEPLOY_DIR / f"run_log_{ts}.txt"

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    return log_path


# ============================================================
# 環境情報
# ============================================================
def collect_env_info():
    info = {
        "executed_at": datetime.now().isoformat(timespec="seconds"),
        "python":      platform.python_version(),
        "os":          f"{platform.system()} {platform.release()}",
        "platform":    platform.platform(),
    }
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:
        info["ultralytics"] = None
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["cuda_version"] = torch.version.cuda
    except Exception:
        info["torch"] = None
    return info


# ============================================================
# データセット情報
# ============================================================
def parse_dataset_yaml(path):
    """dataset.yaml を簡易パース（PyYAML非依存）。"""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    result = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            result[k.strip()] = v.strip()
    return result


def count_images(folder):
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def count_labels(label_dir):
    """(クラス別インスタンス数, 総インスタンス数, 空ファイル数) を返す。"""
    class_counts = Counter()
    total = 0
    empty = 0
    if not label_dir.is_dir():
        return class_counts, total, empty
    for txt in label_dir.glob("*.txt"):
        lines = [l for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            empty += 1
            continue
        for line in lines:
            parts = line.split()
            if len(parts) == 5:
                try:
                    cls = int(parts[0])
                    class_counts[cls] += 1
                    total += 1
                except ValueError:
                    pass
    return class_counts, total, empty


def load_ledger_summary():
    """split_ledger.csv を source/split で集計する。"""
    if not SPLIT_CSV.exists():
        return None
    by_split = Counter()
    by_source = Counter()
    with open(SPLIT_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_split[row["split"]] += 1
            by_source[row["source"]] += 1
    return {"by_split": dict(by_split), "by_source": dict(by_source)}


def collect_dataset_info():
    yaml_info = parse_dataset_yaml(DATA_YAML)
    nc = yaml_info.get("nc")
    try:
        nc = int(nc) if nc is not None else None
    except ValueError:
        nc = None

    # names は 0: can のような行から拾う（簡易）
    names = {}
    for line in (DATA_YAML.read_text(encoding="utf-8").splitlines() if DATA_YAML.exists() else []):
        m = re.match(r"^\s*(\d+)\s*:\s*(.+)$", line)
        if m:
            names[m.group(1)] = m.group(2).strip()

    train_classes, train_total, train_bg = count_labels(LBL_DIR / "train")
    val_classes,   val_total,   val_bg   = count_labels(LBL_DIR / "val")

    return {
        "yaml":              str(DATA_YAML),
        "nc":                nc,
        "names":             names,
        "train_images":      count_images(IMG_DIR / "train"),
        "val_images":        count_images(IMG_DIR / "val"),
        "train_instances":   train_total,
        "val_instances":     val_total,
        "train_classes":     {str(k): v for k, v in train_classes.items()},
        "val_classes":       {str(k): v for k, v in val_classes.items()},
        "train_background":  train_bg,
        "val_background":    val_bg,
        "ledger":            load_ledger_summary(),
    }


# ============================================================
# モデル情報
# ============================================================
def collect_model_info(best_pt, onnx_path):
    info = {}
    try:
        from ultralytics import YOLO as _YOLO
        m = _YOLO(str(best_pt))
        # model.model は nn.Module
        try:
            n_params = sum(p.numel() for p in m.model.parameters())
            info["parameters"] = int(n_params)
        except Exception:
            info["parameters"] = None
        try:
            # GFLOPs は学習ログに出るが、モデル単体からは取りにくい。概算として保持しない。
            info["gflops_note"] = "学習ログを参照"
        except Exception:
            pass
    except Exception as e:
        log.warning(f"[MODEL] モデル情報取得に失敗: {e}")

    info["pt_size_mb"]   = round(best_pt.stat().st_size / (1024 * 1024), 2) if best_pt.exists() else None
    info["onnx_size_mb"] = round(onnx_path.stat().st_size / (1024 * 1024), 2) if onnx_path and onnx_path.exists() else None
    return info


# ============================================================
# 評価
# ============================================================
def evaluate(best_pt, imgsz):
    model = YOLO(str(best_pt))
    r = model.val(data=str(DATA_YAML), imgsz=imgsz, device=0, verbose=False)

    overall = {
        "mAP50":     float(r.box.map50),
        "mAP50-95":  float(r.box.map),
        "mAP75":     float(r.box.map75) if hasattr(r.box, "map75") else None,
        "precision": float(r.box.mp),
        "recall":    float(r.box.mr),
    }
    # F1
    p, rec = overall["precision"], overall["recall"]
    overall["f1"] = round(2 * p * rec / (p + rec), 4) if (p + rec) > 0 else 0.0

    # クラス別（r.box.p, r.box.r, r.box.ap50, r.box.ap はクラスごとのarray）
    per_class = {}
    try:
        idxs = list(getattr(r.box, "ap_class_index", []))
        names_dict = r.names if isinstance(r.names, dict) else {}
        for i, cidx in enumerate(idxs):
            cname = names_dict.get(int(cidx), f"class_{cidx}")
            entry = {
                "ap50":      round(float(r.box.ap50[i]), 4) if i < len(r.box.ap50) else None,
                "ap":        round(float(r.box.ap[i]),   4) if i < len(r.box.ap)   else None,
                "precision": round(float(r.box.p[i]),    4) if i < len(r.box.p)    else None,
                "recall":    round(float(r.box.r[i]),    4) if i < len(r.box.r)    else None,
            }
            per_class[cname] = entry
    except Exception as e:
        log.warning(f"[EVAL] クラス別指標の取得に失敗: {e}")

    return overall, per_class


# ============================================================
# onnx2kmodel 実行
# ============================================================
def try_onnx2kmodel(onnx_path):
    exe = shutil.which("onnx2kmodel")
    if exe:
        cmd = [exe, str(onnx_path)]
    else:
        try:
            subprocess.run(
                ["python", "-m", "onnx2kmodel", "--help"],
                capture_output=True, check=True, timeout=10,
            )
            cmd = ["python", "-m", "onnx2kmodel", str(onnx_path)]
        except Exception:
            log.info("[SKIP] onnx2kmodel が見つかりません。手動で変換してください。")
            return None, {"status": "not_found"}

    log.info(f"[RUN] {' '.join(cmd)}")
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=DEPLOY_DIR)
    except Exception as e:
        log.error(f"[ERROR] onnx2kmodel 実行に失敗: {e}")
        return None, {"status": "exception", "error": str(e)}

    elapsed = round(time.time() - t0, 2)
    if result.returncode != 0:
        log.error(f"[ERROR] onnx2kmodel 失敗 (returncode={result.returncode}, {elapsed}s)")
        if result.stdout:
            log.error("---- stdout ----")
            for line in result.stdout.splitlines():
                log.error(line)
        if result.stderr:
            log.error("---- stderr ----")
            for line in result.stderr.splitlines():
                log.error(line)
        return None, {
            "status": "failed",
            "returncode": result.returncode,
            "elapsed_sec": elapsed,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }

    log.info(f"[OK] onnx2kmodel 成功 ({elapsed}s)")
    if result.stdout:
        for line in result.stdout.splitlines():
            log.info(f"  {line}")

    zips = list(DEPLOY_DIR.glob("*.zip"))
    zip_path = zips[0] if zips else None
    return zip_path, {
        "status": "success",
        "returncode": result.returncode,
        "elapsed_sec": elapsed,
        "zip": zip_path.name if zip_path else None,
        "stdout": result.stdout,
    }


# ============================================================
# CalVer サジェスト
# ============================================================
def suggest_calver_name(best_pt):
    """best.pt の mtime から STCvYYMMDD[.MICRO] を生成する。"""
    if not best_pt.exists():
        return None
    mtime = datetime.fromtimestamp(best_pt.stat().st_mtime)
    base = f"{CALVER_PREFIX}{mtime:%y%m%d}"
    # 同日の既存 deployment を確認（deploy_manifest.json の suggested_model_name を走査）
    return base


# ============================================================
# メイン
# ============================================================
def main():
    log_path = setup_logging()
    t_start = time.time()

    log.info("==================================================")
    log.info(" 03_postprocess.py 実行")
    log.info(f" ログ: {log_path}")
    log.info("==================================================")

    # 1) train_meta.json
    if not TRAIN_META.exists():
        raise FileNotFoundError("train_meta.json がありません。先に 02_train.py を実行してください。")
    meta = json.loads(TRAIN_META.read_text(encoding="utf-8"))
    save_dir = Path(meta["save_dir"])
    onnx_src = Path(meta["onnx_path"])
    best_pt  = save_dir / "weights" / "best.pt"
    imgsz    = meta.get("imgsz", 320)

    log.info(f"[META] run_name : {meta.get('run_name', '-')}")
    log.info(f"[META] save_dir : {save_dir}")
    log.info(f"[META] onnx_src : {onnx_src}")
    log.info(f"[META] imgsz    : {imgsz}")
    if not best_pt.exists():
        raise FileNotFoundError(f"best.pt が見つかりません: {best_pt}")

    DEPLOY_DIR.mkdir(exist_ok=True)

    # 2) 環境・データセット情報
    env_info     = collect_env_info()
    dataset_info = collect_dataset_info()

    log.info("--------------------------------------------------")
    log.info("[ENV]")
    for k, v in env_info.items():
        log.info(f"  {k:16s}: {v}")

    log.info("--------------------------------------------------")
    log.info("[DATASET]")
    log.info(f"  yaml            : {dataset_info['yaml']}")
    log.info(f"  nc              : {dataset_info['nc']}")
    log.info(f"  names           : {dataset_info['names']}")
    log.info(f"  train_images    : {dataset_info['train_images']}")
    log.info(f"  val_images      : {dataset_info['val_images']}")
    log.info(f"  train_instances : {dataset_info['train_instances']} (背景 {dataset_info['train_background']})")
    log.info(f"  val_instances   : {dataset_info['val_instances']} (背景 {dataset_info['val_background']})")
    log.info(f"  train_classes   : {dataset_info['train_classes']}")
    log.info(f"  val_classes     : {dataset_info['val_classes']}")
    if dataset_info["ledger"]:
        log.info(f"  ledger.by_split : {dataset_info['ledger']['by_split']}")
        log.info(f"  ledger.by_source: {dataset_info['ledger']['by_source']}")

    # 3) 評価
    log.info("--------------------------------------------------")
    log.info("[EVAL] best.pt で val を評価中...")
    overall, per_class = evaluate(best_pt, imgsz)

    log.info("[OVERALL]")
    for k, v in overall.items():
        log.info(f"  {k:10s}: {v}")
    log.info("[PER_CLASS]")
    for cname, m in per_class.items():
        log.info(f"  {cname:12s}: AP50={m.get('ap50')}, AP={m.get('ap')}, "
                 f"P={m.get('precision')}, R={m.get('recall')}")

    # 4) モデル情報
    model_info = collect_model_info(best_pt, onnx_src)
    log.info("--------------------------------------------------")
    log.info("[MODEL]")
    for k, v in model_info.items():
        log.info(f"  {k:16s}: {v}")

    # 5) CalVer サジェスト
    suggested_name = suggest_calver_name(best_pt)
    log.info(f"[CALVER] モデル名サジェスト: {suggested_name}")

    # 6) ONNX コピー
    dst_onnx = DEPLOY_DIR / "best.onnx"
    shutil.copy(onnx_src, dst_onnx)
    log.info(f"[COPY] {dst_onnx}")

    # 7) onnx2kmodel
    model_zip, onnx2kmodel_info = try_onnx2kmodel(dst_onnx)
    if model_zip is None:
        log.info("[NEXT] 手動で onnx2kmodel を実行し、model.zip を deployment/ に置いてください。")
    else:
        log.info(f"[NEXT] {model_zip.name} を HUSKYLENS 2 の storage/installation_package/ にコピーしてください。")

    elapsed_total = round(time.time() - t_start, 2)
    log.info(f"[TIME] 所要時間: {elapsed_total} s")

    # 8) 出力ファイル
    # --- metrics.txt（人が読む）---
    metrics_txt = []
    metrics_txt.append(f"run_name : {meta.get('run_name', '-')}")
    metrics_txt.append(f"save_dir : {save_dir}")
    metrics_txt.append(f"imgsz    : {imgsz}")
    metrics_txt.append(f"evaluated_at : {env_info['executed_at']}")
    metrics_txt.append("")
    metrics_txt.append("[overall]")
    for k, v in overall.items():
        metrics_txt.append(f"  {k:10s}: {v}")
    metrics_txt.append("")
    metrics_txt.append("[per_class]")
    for cname, m in per_class.items():
        metrics_txt.append(f"  {cname:12s}: AP50={m.get('ap50')}, AP={m.get('ap')}, "
                           f"P={m.get('precision')}, R={m.get('recall')}")
    metrics_txt.append("")
    metrics_txt.append("[dataset]")
    metrics_txt.append(f"  train_images    : {dataset_info['train_images']}")
    metrics_txt.append(f"  val_images      : {dataset_info['val_images']}")
    metrics_txt.append(f"  train_instances : {dataset_info['train_instances']} (背景 {dataset_info['train_background']})")
    metrics_txt.append(f"  val_instances   : {dataset_info['val_instances']} (背景 {dataset_info['val_background']})")
    metrics_txt.append(f"  train_classes   : {dataset_info['train_classes']}")
    metrics_txt.append(f"  val_classes     : {dataset_info['val_classes']}")
    metrics_txt.append("")
    metrics_txt.append("[environment]")
    for k, v in env_info.items():
        metrics_txt.append(f"  {k:16s}: {v}")
    metrics_txt.append("")
    metrics_txt.append("[model]")
    for k, v in model_info.items():
        metrics_txt.append(f"  {k:16s}: {v}")
    metrics_txt.append("")
    metrics_txt.append(f"suggested_model_name : {suggested_name}")
    (DEPLOY_DIR / "metrics.txt").write_text("\n".join(metrics_txt) + "\n", encoding="utf-8")

    # --- metrics.json（機械が読む）---
    metrics_json = {
        "run_name":     meta.get("run_name"),
        "save_dir":     str(save_dir),
        "imgsz":        imgsz,
        "overall":      overall,
        "per_class":    per_class,
        "dataset":      dataset_info,
        "environment":  env_info,
        "model":        model_info,
    }
    (DEPLOY_DIR / "metrics.json").write_text(
        json.dumps(metrics_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # --- deploy_manifest.json（全部入り）---
    manifest = {
        "generated_at":        env_info["executed_at"],
        "log_file":            str(log_path),
        "suggested_model_name": suggested_name,
        "husky_model_id":      None,   # 手動で記入（例: 129）
        "calver_format":       "0Y0M0D[.MICRO]",
        "run_name":            meta.get("run_name"),
        "save_dir":            str(save_dir),
        "imgsz":               imgsz,
        "overall":             overall,
        "per_class":           per_class,
        "dataset":             dataset_info,
        "environment":         env_info,
        "model":               model_info,
        "onnx": {
            "path":        str(dst_onnx),
            "size_mb":     model_info.get("onnx_size_mb"),
        },
        "onnx2kmodel":         onnx2kmodel_info,
        "model_zip":           str(model_zip) if model_zip else None,
        "elapsed_sec":         elapsed_total,
    }
    manifest_path = DEPLOY_DIR / "deploy_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    log.info("--------------------------------------------------")
    log.info("[DONE] 出力ファイル:")
    log.info(f"  {DEPLOY_DIR / 'metrics.txt'}")
    log.info(f"  {DEPLOY_DIR / 'metrics.json'}")
    log.info(f"  {manifest_path}")
    log.info(f"  {log_path}")
    log.info(f"  {dst_onnx}")
    if model_zip:
        log.info(f"  {model_zip}")
    log.info("")
    log.info(f"次のステップ:")
    log.info(f"  1) deploy_manifest.json の 'suggested_model_name' を確認")
    log.info(f"  2) 'husky_model_id' に実機のモデルIDを記入（例: 129）")
    log.info(f"  3) model.zip を HUSKYLENS 2 の storage/installation_package/ にコピー")
    log.info(f"  4) 本体で 'Model Installation' を実行")
    log.info("==================================================")


if __name__ == "__main__":
    main()