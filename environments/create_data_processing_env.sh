#!/usr/bin/env bash
set -e
cd ~/MCT/SEM-5/MLOps/FINAL
cd ./environments

ls

az ml environment create --file data_processing.yaml

