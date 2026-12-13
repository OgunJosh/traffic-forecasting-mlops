#!/usr/bin/env bash
set -e

run_id=$(az ml job create --file pipeline.yaml)