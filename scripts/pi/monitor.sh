#!/usr/bin/env bash
# Log the Pi's health every few seconds while you run a test (Ctrl+C to stop).
#
#   bash scripts/pi/monitor.sh            # every 5 s -> pi_monitor.csv
#   bash scripts/pi/monitor.sh 2 run1.csv # every 2 s -> run1.csv
#
# Columns: time, temp_c, arm_mhz (CPU clock; a Pi 3 should show about 1200 under load,
# a Pi 3B+ about 1400; much lower means it is being throttled), throttled (hex),
# llama_rss_mb (llama-server memory), mem_used_mb, mem_avail_mb, swap_used_mb, load1.
#
# `throttled` must stay 0x0. Bits: 0x1 under-voltage now, 0x4 throttled now, 0x8 soft
# temperature limit now; 0x10000 / 0x40000 / 0x80000 = under-voltage / throttling /
# temperature limit HAS happened since boot. Under-voltage means the power supply or
# cable is too weak, and it slows the CPU down, so fix it before trusting speed numbers.
INTERVAL="${1:-5}"
OUT="${2:-pi_monitor.csv}"

echo "time,temp_c,arm_mhz,throttled,llama_rss_mb,mem_used_mb,mem_avail_mb,swap_used_mb,load1" | tee "$OUT"
while true; do
    now=$(date +%T)
    temp=$(vcgencmd measure_temp | sed "s/[^0-9.]//g")
    thr=$(vcgencmd get_throttled | cut -d= -f2)
    mhz=$(vcgencmd measure_clock arm | cut -d= -f2 | awk '{printf "%.0f", $1 / 1000000}')
    rss=$(ps -o rss= -C llama-server | awk '{s += $1} END {printf "%.0f", s / 1024}')
    read -r used avail <<<"$(free -m | awk '/^Mem:/ {print $3, $7}')"
    swap=$(free -m | awk '/^Swap:/ {print $3}')
    load=$(cut -d' ' -f1 /proc/loadavg)
    echo "$now,$temp,${mhz:-0},$thr,${rss:-0},$used,$avail,$swap,$load" | tee -a "$OUT"
    sleep "$INTERVAL"
done
