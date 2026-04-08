#!/bin/bash
# ── spin_up.sh ────────────────────────────────────────────────────────────────
# Launches a GPU EC2 instance, pulls your code, builds and runs Docker.
# Run this from your local machine.
#
# Prerequisites:
#   - AWS CLI installed and configured (aws configure)
#   - Your keypair .pem file exists at KEY_PATH
#   - Docker Hub account (or use ECR — see comments below)
# ─────────────────────────────────────────────────────────────────────────────

set -e   # exit immediately if any command fails

# ── config — edit these ───────────────────────────────────────────────────────
INSTANCE_TYPE="g4dn.xlarge"          # cheapest GPU: 1x T4, ~$0.53/hr
AMI_ID="ami-0c7217cdde317cfec"       # Deep Learning AMI (Ubuntu 22.04) us-east-1
                                      # find yours: aws ec2 describe-images ...
KEY_NAME="your-keypair-name"          # name of your keypair in AWS console
KEY_PATH="~/.ssh/your-keypair.pem"   # local path to the .pem file
SECURITY_GROUP="sg-xxxxxxxxxx"        # must allow SSH inbound (port 22)
DOCKER_IMAGE="yourdockerhub/ppo-robotics:latest"
REPO_URL="https://github.com/yourusername/ppo-robotics.git"

# ── launch instance ───────────────────────────────────────────────────────────
echo "[spin_up] launching $INSTANCE_TYPE instance..."

INSTANCE_ID=$(aws ec2 run-instances \
  --image-id           $AMI_ID \
  --instance-type      $INSTANCE_TYPE \
  --key-name           $KEY_NAME \
  --security-group-ids $SECURITY_GROUP \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":50}}]' \
  --query 'Instances[0].InstanceId' \
  --output text)

echo "[spin_up] instance id: $INSTANCE_ID"
echo "[spin_up] waiting for instance to be running..."
aws ec2 wait instance-running --instance-ids $INSTANCE_ID

# get public IP
PUBLIC_IP=$(aws ec2 describe-instances \
  --instance-ids $INSTANCE_ID \
  --query 'Reservations[0].Instances[0].PublicIpAddress' \
  --output text)

echo "[spin_up] instance is running at $PUBLIC_IP"
echo "[spin_up] saving instance id for stop script..."
echo $INSTANCE_ID > /tmp/ppo_instance_id.txt

# wait for SSH to be ready (takes ~30s after "running")
echo "[spin_up] waiting 40s for SSH to come up..."
sleep 40

# ── SSH in and start training ─────────────────────────────────────────────────
echo "[spin_up] connecting and starting training..."

ssh -i $KEY_PATH -o StrictHostKeyChecking=no ubuntu@$PUBLIC_IP << REMOTE
  set -e
  echo "=== pulling code ==="
  git clone $REPO_URL
  cd ppo-robotics

  echo "=== building docker image ==="
  docker build -t ppo-robotics .

  echo "=== starting training (detached) ==="
  # --gpus all         → give container access to the T4 GPU
  # -v $(pwd)/results  → mount results dir so files persist after container stops
  # -d                 → detached: runs in background so SSH disconnect doesn't kill it
  docker run --gpus all \
    -v \$(pwd)/results:/app/results \
    -d --name ppo_training \
    ppo-robotics

  echo "=== training started. container name: ppo_training ==="
  echo "=== to watch logs: docker logs -f ppo_training ==="
REMOTE

echo ""
echo "[spin_up] done. instance: $INSTANCE_ID  ip: $PUBLIC_IP"
echo "[spin_up] to watch training:  ssh -i $KEY_PATH ubuntu@$PUBLIC_IP 'docker logs -f ppo_training'"
echo "[spin_up] to get results:     bash aws/download_results.sh $PUBLIC_IP"
echo "[spin_up] to stop instance:   bash aws/stop_instance.sh"
