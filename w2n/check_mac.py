"""Tells you what this Mac can do. Run:  ./w2n check_mac.py"""
import importlib, os, platform, shutil, subprocess, sys


def sh(c):
    try:
        return subprocess.check_output(c, shell=True, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "?"


print("python      :", sys.version.split()[0], "|", platform.platform())
print("chip        :", sh("sysctl -n machdep.cpu.brand_string"), "| arch:", platform.machine())
mem = sh("sysctl -n hw.memsize")
ram = int(mem) / 2 ** 30 if mem.isdigit() else 0
print("RAM         : %.0f GB" % ram)
print("free disk   :", sh("df -h ~ | tail -1 | awk '{print $4}'"))
for m in ["numpy", "scipy", "requests", "torch", "transformers", "peft", "mlx", "mlx_whisper", "mlx_lm", "kokoro", "whisper_normalizer", "jiwer"]:
    try:
        x = importlib.import_module(m)
        print("%-18s OK %s" % (m, getattr(x, "__version__", "")))
    except Exception as e:
        print("%-18s MISSING (%s)" % (m, str(e)[:60]))
try:
    import torch
    print("MPS (Apple GPU) available:", torch.backends.mps.is_available())
except Exception:
    pass
for t in ["ffmpeg", "espeak-ng", "uv", "git"]:
    print("%-12s :" % t, shutil.which(t) or "MISSING  -> brew install " + t)
print("GROQ_API_KEY:", "set" if os.environ.get("GROQ_API_KEY") else "not set (only needed for the free cloud option)")
print("lip env     :", "found" if os.path.exists(os.path.join(os.environ.get("W2N_HOME") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"), "lipenv", "bin", "python")) else "not installed (optional: ./setup_lips.sh)")
print()
if platform.machine() != "arm64":
    print("NOTE: Intel Mac -> MLX does not run. Use --backend hf (slow) or --backend groq (free cloud).")
if ram and ram < 16:
    print("NOTE: under 16 GB -> use whisper-small.en only, skip LoRA training on larger models, use LLM qwen 3B or the cloud LLM.")
