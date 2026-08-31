#!/bin/bash
set -e

echo "================================================================================"
echo "  BUILDING AND EXPORTING ISLES'26 GRAND CHALLENGE DOCKER CONTAINER"
echo "================================================================================"

docker build --platform linux/amd64 -t isles26_algorithm .

echo "[INFO] Exporting container archive: isles26_algorithm_submission.tar.gz"
docker save isles26_algorithm | gzip -c > isles26_algorithm_submission.tar.gz

echo "================================================================================"
echo "  SUCCESS! Upload isles26_algorithm_submission.tar.gz to Grand Challenge"
echo "================================================================================"
