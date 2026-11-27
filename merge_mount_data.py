from pathlib import Path
import shutil, random

# ===== 設定 =====
NEW_IMAGES = Path("./new_dataset/images")   # 新データの画像
NEW_LABELS = Path("./new_dataset/labels")   # 新データのラベル
DST_TRAIN_IMG = Path("./dataset_split/images/train")
DST_TRAIN_LBL = Path("./dataset_split/labels/train")
DST_TEST_IMG  = Path("./dataset_mount_test/images/val")   # 新視点テスト
DST_TEST_LBL  = Path("./dataset_mount_test/labels/val")
TEST_RATIO = 0.2   # 新データの20%をテストへ
SEED = 42

random.seed(SEED)
DST_TEST_IMG.mkdir(parents=True, exist_ok=True)
DST_TEST_LBL.mkdir(parents=True, exist_ok=True)

imgs = sorted([f for f in NEW_IMAGES.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
random.shuffle(imgs)
n_test = max(1, int(len(imgs) * TEST_RATIO))
test_files = imgs[:n_test]
train_files = imgs[n_test:]

def copy_pair(img_path, dst_img_dir, dst_lbl_dir, prefix):
    new_name = prefix + img_path.name
    shutil.copy(img_path, dst_img_dir / new_name)
    label = NEW_LABELS / (img_path.stem + ".txt")
    if label.exists():
        shutil.copy(label, dst_lbl_dir / (Path(new_name).stem + ".txt"))
    else:
        (dst_lbl_dir / (Path(new_name).stem + ".txt")).touch()  # 背景画像用の空ラベル
        print(f"[背景扱い] {new_name}")

for img in train_files:
    copy_pair(img, DST_TRAIN_IMG, DST_TRAIN_LBL, "mount_")
for img in test_files:
    copy_pair(img, DST_TEST_IMG, DST_TEST_LBL, "mounttest_")

print(f"新データ: trainへ{len(train_files)}枚, mount_testへ{len(test_files)}枚")