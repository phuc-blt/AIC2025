#!/bin/bash

# Host API server
HOST="localhost"

# Mapping API -> port theo BashScriptRun.sh
declare -A APIs=(
  ["MetaCLIP"]="8594"
  ["DFN5B"]="8595"
  #["JinaCLIP"]="8597"
  #["LongCLIP"]="8595"
  ["LLM2CLIP"]="8596"
  #["SigLIP2"]="8599"
  #["LaionCLIP"]="8596"
  #["EvaCLIP"]="8596"
  #["Combine"]="8597"
  #["Translate"]="8598"
  #["Web"]="8600"
)

#-------------------------------------------#

# Danh sách các câu test
TEXTS=(
  "pink tanktop shopping"
  "red car on street"
  "happy kids playing in park"
  "sunset over mountains"
  "monkey play with sock"
)

echo "Bắt đầu gửi batch câu text đến các API..."

for TEXT in "${TEXTS[@]}"; do
  # Encode URL param text
  ENCODED_TEXT=$(python3 -c "import urllib.parse; print(urllib.parse.quote('''$TEXT'''))")

  for api in "${!APIs[@]}"; do
    PORT=${APIs[$api]}
    URL="http://$HOST:$PORT/predict?text=$ENCODED_TEXT"

    echo "------------------------------"
    echo "Gửi request đến $api với text: '$TEXT'"
    
    # Chỉ gửi request, không lưu
    curl -s "$URL" > /dev/null
  done
done

echo "Hoàn thành gửi batch request."
