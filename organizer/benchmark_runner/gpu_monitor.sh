#!/usr/bin/env bash
# Sample GPU utilisation of a running attempt every 30 s; integrate to GPU-hours afterwards with
#   awk -F, '$3>5 {n++} END {print n*30/3600 " GPU-h"}' gpu_samples.csv
OUT=${1:-gpu_samples.csv}
while true; do
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader >> "$OUT"
  sleep 30
done
