# PPO — Proximal Policy Optimization

PyTorch implementation of PPO trained on Gymnasium environments, deployable to AWS EC2 GPU instances via Docker.

## Files

| File | What it is |
|------|-----------|
| `ppo_agent.py` | ActorCritic network + PPOAgent (algorithm) |
| `train.py` | Training loop — run this to train |
| `evaluate.py` | Load a checkpoint and test the policy |
| `configs/ppo_config.yaml` | All hyperparameters |
| `Dockerfile` | Container definition |
| `aws/spin_up.sh` | Launch EC2 and start training |
| `aws/stop_instance.sh` | Stop EC2 when done (stops billing) |

## Run locally (CPU — for debugging)

```bash
# build the image
make build

# train (CPU, slow but works for debugging)
make run-local

# evaluate latest checkpoint
make evaluate-local
```

## Deploy to AWS EC2 (GPU)

```bash
# 1. edit aws/spin_up.sh with your keypair, AMI, security group
# 2. launch instance and start training
make spin-up

# 3. watch training logs
make logs

# 4. download results when done
make download IP=<ec2-public-ip>

# 5. STOP THE INSTANCE (important — stops billing)
make stop

# 6. evaluate locally
python evaluate.py
```

## Results

LunarLander-v2 — mean reward after 500k steps: **~230**
