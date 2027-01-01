#!/bin/bash
# runs the ashwani steps one after another : sft -> reward model -> ppo
# waits for pretraining to finish first , everything goes to log/rlhf_output.txt
cd "$(dirname "$0")"
PY=${PY:-python}
export LOG_DIR=log
OUT=log/rlhf_output.txt
while pgrep -f train_tiny.py > /dev/null; do sleep 30; done
echo "pretraining done , starting rlhf $(date)" >> $OUT
for s in sft.py reward_model.py ppo.py; do
  echo "================ $s  $(date)" >> $OUT
  $PY -u $s >> $OUT 2>&1 || { echo "$s failed" >> $OUT; exit 1; }
done
echo "================ all done $(date)" >> $OUT
