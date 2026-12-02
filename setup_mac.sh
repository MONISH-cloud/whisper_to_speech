#!/usr/bin/env bash
# One-time setup of the main environment (Python 3.11 in ./work/env). Takes ~10-20 minutes, mostly downloads.
set -e
echo "== whisper-to-normal-speech: Mac setup"
if ! command -v brew >/dev/null; then
  echo "Homebrew is missing. Install it from https://brew.sh then run this again."; exit 1
fi
brew install ffmpeg espeak-ng uv git

W="$(cd "$(dirname "$0")" && pwd)/work"; mkdir -p "$W"
if [ ! -x "$W/env/bin/python" ]; then uv venv --python 3.11 "$W/env"; fi
PIP="uv pip install --python $W/env/bin/python"

echo "== core packages"
$PIP numpy scipy soundfile requests tqdm jiwer whisper-normalizer huggingface_hub
echo "== PyTorch + Hugging Face (for fine-tuning and the hf backend)"
$PIP torch transformers peft accelerate
if [ "$(uname -m)" = "arm64" ]; then
  echo "== Apple Silicon: MLX (fast local Whisper and local LLM)"
  $PIP mlx mlx-whisper mlx-lm
else
  echo "Intel Mac detected: skipping MLX. Use --backend hf or --backend groq."
fi
echo "== web page"
$PIP gradio
echo "== Kokoro voice"
$PIP kokoro "misaki[en]"
echo "== Kokoro's English text model"
$PIP "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
  || echo "(could not install the spaCy model now; Kokoro will try on first use)"
chmod +x "$(dirname "$0")/run" 2>/dev/null || true

echo
echo "== check"
VIRTUAL_ENV="$W/env" "$W/env/bin/python" "$(dirname "$0")/w2n/check_mac.py"
echo
echo "Next:  ./run speak.py --sentence 'Pull the lever down slowly.' --out hello.wav   (downloads Kokoro, ~330 MB, first time)"
