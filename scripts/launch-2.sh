#!/usr/bin/env bash
# 文言：與 launch.sh 同，唯日誌異名；薄裹之，免得兩本相乖。
set -uo pipefail
exec "$(dirname "$0")/launch.sh" bench-run-2.log
