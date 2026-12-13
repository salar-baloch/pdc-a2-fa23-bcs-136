#!/bin/bash
# Jenkins Freestyle -> Execute shell:   bash jenkins/build.sh
# Needs env (from Jenkins Credentials bindings): KAGGLE_USERNAME KAGGLE_KEY DOCKER_USER DOCKER_TOKEN
set -euo pipefail
export PATH="$PATH:$HOME/.local/bin:/usr/local/bin"
APP_URL="${APP_URL:-http://localhost:8000}"
ACCEL_FLAG="${ACCEL_FLAG:-}"        # e.g. "--accelerator NvidiaTeslaT4" -> check: kaggle kernels push --help
BATCH_DS="$KAGGLE_USERNAME/food101-batches"
CKPT_DS="$KAGGLE_USERNAME/food101-ckpt"
KERNEL="$KAGGLE_USERNAME/food101-train"
IMG="$DOCKER_USER/fa23-bcs-136-food101"

# (1) which batch did the latest commit add/change?
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n1 || true)
if [ -z "$BATCH" ]; then echo "No batch file in latest commit. Stopping."; exit 0; fi
echo "Batch file: $BATCH"

rm -rf work out && mkdir -p work/batch work/ckpt
cp "$BATCH" work/batch/
cat > work/batch/dataset-metadata.json <<META
{"title":"food101-batches","id":"$BATCH_DS","licenses":[{"name":"CC0-1.0"}]}
META
kaggle datasets version -p work/batch -m "build $BUILD_NUMBER"
sleep 20
for i in $(seq 1 40); do
  S=$(kaggle datasets status "$BATCH_DS" 2>&1 || true); echo "dataset status: $S"
  echo "$S" | grep -qi ready && break
  sleep 15
done

# (2) start retraining on Kaggle (T4 x2)
kaggle kernels push -p kaggle/ $ACCEL_FLAG
sleep 60   # let the new run register so we don't read the previous run's status

# (3)+(4) wait while Kaggle queues/runs (up to 12 h); fail ONLY if Kaggle reports an error
EXPECT=$(basename "$BATCH" .csv)
MAX_POLLS=1440          # 1440 x 30 s = 12 hours
DONE=0
for i in $(seq 1 $MAX_POLLS); do
  S=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  echo "[$i] $(date +%T) $S"
  if echo "$S" | grep -qiE 'has status.*(error|cancel)'; then echo "Kaggle run FAILED"; exit 1; fi
  if echo "$S" | grep -qiE 'has status.*complete'; then
    rm -rf out
    if kaggle kernels output "$KERNEL" -p out && [ -f out/model.pt ] && [ -f out/metrics.json ] \
       && [ "$(jq -r .trained_on_batch out/metrics.json)" = "$EXPECT" ]; then DONE=1; break; fi
    echo "Complete status belongs to an older run; still waiting for this one"
  fi
  sleep 30              # queued / running -> keep waiting
done
[ "$DONE" = 1 ] || { echo "Gave up after 12 hours"; exit 1; }
jq ".model_version=\"build-$BUILD_NUMBER\"" out/metrics.json > out/m.tmp && mv out/m.tmp out/metrics.json
grep -i "GPUs:" out/*.log 2>/dev/null | head -1 || true

# Gate
NEW=$(jq -r .accuracy out/metrics.json)
OLD=$(curl -s -m 10 "$APP_URL/accuracy" | jq -r '.accuracy // 0' 2>/dev/null || echo 0)
[ -n "$OLD" ] || OLD=0
echo "new accuracy=$NEW  running accuracy=$OLD"
if python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$OLD') else 1)"; then
  cp out/model.pt out/metrics.json work/ckpt/
  cat > work/ckpt/dataset-metadata.json <<META
{"title":"food101-ckpt","id":"$CKPT_DS","licenses":[{"name":"CC0-1.0"}]}
META
  kaggle datasets version -p work/ckpt -m "build $BUILD_NUMBER"
  cp out/model.pt out/metrics.json .
  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker build -t "$IMG:latest" -t "$IMG:build-$BUILD_NUMBER" .
  docker push "$IMG:latest"; docker push "$IMG:build-$BUILD_NUMBER"
  docker rm -f food101 || true
  docker run -d --name food101 --restart always -p 8000:8000 "$IMG:latest"
  echo "model deployed"
else
  echo "model rejected"
fi
