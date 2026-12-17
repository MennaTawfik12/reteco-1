#!/bin/bash
# usage: bash loadtest/step_test.sh http://127.0.0.1:8000 local
HOST=${1:-http://127.0.0.1:8000}
TAG=${2:-local}
STEPS=${3:-"5 10 20 40"}
for u in $STEPS; do
  echo "=== $u users ==="
  locust -f loadtest/locustfile.py --host "$HOST" --headless \
    -u $u -r $u -t 60s --csv loadtest/${TAG}_${u}users 2>&1 | tail -n 16
  curl -s "$HOST/metrics"; echo
done