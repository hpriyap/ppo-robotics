#!/bin/bash
# ── download_results.sh ───────────────────────────────────────────────────────
# Copies the results/ folder from EC2 to your local machine.
# Usage:  bash aws/download_results.sh <ec2-public-ip>
# ─────────────────────────────────────────────────────────────────────────────

set -e

KEY_PATH="~/.ssh/your-keypair.pem"   # edit this
PUBLIC_IP=${1:?"Usage: bash download_results.sh <ec2-public-ip>"}

echo "[download] pulling results from $PUBLIC_IP..."

scp -i $KEY_PATH -r \
  ubuntu@$PUBLIC_IP:~/ppo-robotics/results/ \
  ./results_from_ec2/

echo "[download] done. files saved to ./results_from_ec2/"
echo "[download] run:  python evaluate.py  to check the policy"
