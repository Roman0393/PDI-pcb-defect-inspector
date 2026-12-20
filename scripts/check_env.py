"""Проверка окружения. Запуск: python scripts/check_env.py"""
from __future__ import annotations
import importlib, json, platform, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ["numpy", "cv2", "yaml", "requests", "PIL", "pillow_heif", "fastapi", "multipart"]
OPTIONAL = ["torch", "torchvision", "ultralytics", "anomalib", "sklearn", "matplotlib", "pandas"]


def main() -> int:
    fails, warns, gpu = [], [], {}
    print(f"Python {sys.version.split()[0]} | {platform.system()} {platform.release()}")
    for name in CORE:
        try:
            importlib.import_module(name); print(f"[PASS] {name}")
        except Exception as e:
            fails.append(name); print(f"[FAIL] {name}: {e}")
    for name in OPTIONAL:
        try:
            importlib.import_module(name); print(f"[PASS] {name}")
        except Exception as e:
            warns.append(name); print(f"[WARN] {name}: {e}")
    try:
        import torch
        gpu = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
        if torch.cuda.is_available():
            gpu["device"] = torch.cuda.get_device_name(0)
            gpu["capability"] = list(torch.cuda.get_device_capability(0))
            gpu["tensor_op_ok"] = bool((torch.zeros(8, device="cuda") + 1).sum().item() == 8)
            print(f"[PASS] GPU {gpu['device']} sm_{gpu['capability'][0]}{gpu['capability'][1]}")
        else:
            print("[WARN] CUDA недоступна — работа на CPU")
    except Exception as e:
        fails.append("torch-gpu"); print(f"[FAIL] GPU: {e}")
    for d in ["data/raw", "data/processed", "data/sessions", "data/demo",
              "scripts", "src", "web", "results", "runs"]:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "env_report.json").write_text(
        json.dumps({"python": sys.version.split()[0], "fails": fails, "warns": warns, "gpu": gpu},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("ИТОГ:", ("FAIL: " + ",".join(fails)) if fails else ("OK, warns: " + ",".join(warns)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())