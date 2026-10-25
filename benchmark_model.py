from ultralytics.utils.benchmarks import benchmark

MODEL_PATH = r"D:\program\2026_CapstoneProject\Python\runs\detect\runs\train\trash_model-6\weights\best.pt"
DATA_YAML  = r"D:\program\2026_CapstoneProject\Python\dataset\dataset.yaml"

def main():
    benchmark(
        model=MODEL_PATH,
        data=DATA_YAML,
        imgsz=320,
        device=0,
        half=False,
        workers=0,   # Windowsでは必須
    )

if __name__ == "__main__":
    main()