#!/bin/bash
# ── stop_instance.sh ──────────────────────────────────────────────────────────
# Stops (NOT terminates) the EC2 instance. Disk is preserved. Billing stops.
# Run this as soon as training finishes. A g4dn.xlarge costs ~$0.53/hr.
# ─────────────────────────────────────────────────────────────────────────────

set -e

INSTANCE_ID=${1:-$(cat /tmp/ppo_instance_id.txt 2>/dev/null)}

if [ -z "$INSTANCE_ID" ]; then
  echo "Usage: bash stop_instance.sh <instance-id>"
  echo "   or: run spin_up.sh first (it saves the id to /tmp/ppo_instance_id.txt)"
  exit 1
fi

echo "[stop] stopping instance $INSTANCE_ID ..."
aws ec2 stop-instances --instance-ids $INSTANCE_ID
aws ec2 wait instance-stopped --instance-ids $INSTANCE_ID
echo "[stop] instance stopped. billing has stopped."
echo "[stop] to restart later: aws ec2 start-instances --instance-ids $INSTANCE_ID"
