#!/usr/bin/env bash
set -e
cd ~/MCT/SEM-5/MLOps/FINAL
cd ./components/data_processing


ls

az ml component create --file data_prep.yaml
az ml component create --file data_split.yaml
