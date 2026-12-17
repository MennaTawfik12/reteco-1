#!/bin/bash
# usage: bash loadtest/failure_test.sh http://127.0.0.1:8000 failure 5
HOST=${1:-http://127.0.0.1:8000}
TAG=${2:-failure}
USERS=${3:-5}
TOKEN=${ADMIN_TOKEN:-dev}
MARK_FALLBACK=0 locust -f loadtest/locustfile.py --host "$HOST" --headless \
  -u $USERS -r $USERS -t 180s --csv loadtest/${TAG} --html loadtest/${TAG}.html \
  > loadtest/${TAG}_log.txt 2>&1 &
PID=$!
sleep 60; echo "model OFF at $(date +%T)"; curl -s -X POST "$HOST/admin/model?state=off&token=$TOKEN"; echo
sleep 60; echo "model ON at $(date +%T)";  curl -s -X POST "$HOST/admin/model?state=on&token=$TOKEN"; echo
wait $PID
tail -n 25 loadtest/${TAG}_log.txt
curl -s "$HOST/metrics"; echo