#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
DATA_DIR=./traffic_iot
DATA_NAME="traffic_iot_raw"


echo "Checking if data asset '$DATA_NAME' exists..."
if az ml data show --name "$DATA_NAME" --version 1 >/dev/null 2>&1; then
  echo "✓ Data asset '$DATA_NAME' already exists. Skipping upload."
  exit 0
fi

echo "Data asset '$DATA_NAME' not found. Creating it..."

mkdir -p "$DATA_DIR"
curl -L -o "$DATA_DIR/ml-iot.zip" \
  "https://www.kaggle.com/api/v1/datasets/download/vetrirah/ml-iot"

apt-get update -qq
apt-get install -y unzip

unzip -o "$DATA_DIR/ml-iot.zip" -d "$DATA_DIR"

az ml data create -f upload_data_asset.yaml --debug
echo "✓ Data asset '$DATA_NAME' created successfully!"
