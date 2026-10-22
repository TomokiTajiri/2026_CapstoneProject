
import time
from datetime import datetime
from pathlib import Path

import serial

# Arduino側と同じ通信速度
BAUD = 921600

# このPythonファイルと同じ場所に保存用フォルダを作る
OUT_DIR = Path(__file__).resolve().parent / "xiao_captures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_exact(ser, size):
    """指定されたバイト数をすべて受信する"""
    data = bytearray()

    while len(data) < size:
        chunk = ser.read(size - len(data))

        if not chunk:
            return None

        data.extend(chunk)

    return bytes(data)


def ask_port():
    """COMポートを対話形式で入力してもらう"""
    while True:
        port = input(
            "COMポート番号を入力してください（例: COM4）: "
        ).strip().upper()

        if port.startswith("COM") and port[3:].isdigit():
            return port

        print("入力が正しくありません。例のように COM4 と入力してください。")


def ask_label():
    """保存する画像のクラスを選んでもらう"""
    while True:
        print("\n保存する画像の種類を選択してください")
        print("1: can（缶）")
        print("2: pet_bottle（ペットボトル）")

        choice = input("番号を入力してください（1 または 2）: ").strip()

        if choice == "1":
            return "can"
        elif choice == "2":
            return "pet_bottle"

        print("1 または 2 を入力してください。")


def main():
    port = ask_port()
    label = ask_label()

    print(f"\n接続先: {port}")
    print(f"保存するクラス: {label}")
    print(f"保存先: {OUT_DIR}")
    print("XIAOに接続しています...")

    try:
        with serial.Serial(port, BAUD, timeout=10) as ser:
            # USB接続時の再起動を待つ
            time.sleep(2)

            print("\n受信開始。終了するには Ctrl+C を押してください。")

            while True:
                # IMG,画像サイズ のヘッダーを読む
                line = ser.readline()

                if not line:
                    continue

                header = line.decode("ascii", errors="ignore").strip()

                if not header.startswith("IMG,"):
                    if header.startswith("ERR,"):
                        print(f"XIAO側エラー: {header}")
                    continue

                try:
                    size = int(header.split(",", 1)[1])
                except ValueError:
                    print("ヘッダーを読み取れません:", header)
                    continue

                # 不正なサイズによる大量確保を防ぐ
                if size <= 0 or size > 1_000_000:
                    print("画像サイズが不正です:", size)
                    continue

                # JPEGデータを受信
                image_data = read_exact(ser, size)

                if image_data is None:
                    print("画像の受信が途中で止まりました。")
                    break

                # Arduino側が付けた区切り文字を読み取る
                ser.read(1)

                # 日時を含むファイル名を作成
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = OUT_DIR / f"{label}_{timestamp}.jpg"

                filename.write_bytes(image_data)

                print(f"保存: {filename.name} ({size:,} bytes)")

    except serial.SerialException as e:
        print(f"\nUSBシリアル接続エラー: {e}")
        print("COM番号が正しいか、Arduino IDEのシリアルモニタが閉じているか確認してください。")

    except KeyboardInterrupt:
        print("\n画像の受信を終了しました。")


if __name__ == "__main__":
    main()
