#!/usr/bin/env bash
# OPTIONAL lip-reading environment (separate Python 3.8 so it cannot break the main one).
# The lip model (mpc001/Visual_Speech_Recognition_for_Multiple_Languages) is lips-only, trained on normal TV-style faces.
set -e
W="$(cd "$(dirname "$0")" && pwd)/work"
command -v uv >/dev/null || brew install uv
[ -d "$W/vsr" ] || git clone https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages "$W/vsr"
[ -x "$W/lipenv/bin/python" ] || uv venv --python 3.8 "$W/lipenv"
PIP="uv pip install --python $W/lipenv/bin/python"

echo "== torch for Python 3.8"
$PIP torch torchvision torchaudio
echo "== the repo's requirements (each line separately, so one bad pin does not stop the rest)"
SKIPPED=""
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ""|\#*) continue;; esac
  $PIP "$line" >/dev/null 2>&1 || SKIPPED="$SKIPPED\n  $line"
done < "$W/vsr/requirements.txt"
echo "== face tracker + helpers"
# mediapipe 1.x needs Python >= 3.9 and dropped mp.solutions (used by the repo), so pin 0.10.x
$PIP "mediapipe<0.10.15" opencv-python hydra-core omegaconf sentencepiece scikit-image av || true
[ -n "$SKIPPED" ] && printf "Skipped requirement lines (try them by hand if an import fails later):$SKIPPED\n"

cat <<EOF

================ MANUAL STEP (the model files are on Google Drive, so a script cannot fetch them) ================
1. Open https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages and find the Model Zoo table.
2. Download for English (LRS3):  the VISUAL-ONLY model (WER 19.1)   and   the LRS3 LANGUAGE MODEL.
3. Unzip them so these folders exist:
     $W/vsr/benchmarks/LRS3/models/...
     $W/vsr/benchmarks/LRS3/language_models/...
4. See the config names:   ls $W/vsr/configs
5. Test on any short video of a face talking (silent is fine, only the lips are used):
     cd $W/vsr && $W/lipenv/bin/python infer.py config_filename=configs/<the LRS3 visual config>.ini data_filename=/path/to/video.mp4 detector=mediapipe
   It should print the words it read. Then use  --config configs/<name>.ini  with lipread.py.
===================================================================================================================
EOF
