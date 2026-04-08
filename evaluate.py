import os
import yaml
import argparse
import torch
import numpy as np
import gymnasium as gym

from ppo_agent import PPOAgent


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(cfg, checkpoint_path, n_episodes=10, render=False):
    # ── setup ────────────────────────────────────────────────────────────────
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    render_mode = "human" if render else None
    env      = gym.make(cfg["env_id"], render_mode=render_mode)

    obs_dim  = env.observation_space.shape[0]
    act_dim  = (env.action_space.n
                if hasattr(env.action_space, "n")
                else env.action_space.shape[0])

    # ── load agent ───────────────────────────────────────────────────────────
    agent = PPOAgent(obs_dim, act_dim, cfg)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    agent.net.load_state_dict(ckpt["model_state"])
    agent.net.eval()                          # disables dropout etc. if any
    print(f"[evaluate] loaded checkpoint: {checkpoint_path}")
    print(f"[evaluate] trained to step:   {ckpt['timestep']}")
    print(f"[evaluate] running {n_episodes} episodes on {cfg['env_id']}\n")

    # ── evaluation loop ──────────────────────────────────────────────────────
    rewards = []

    for ep in range(n_episodes):
        obs, _    = env.reset()
        ep_reward = 0.0
        done      = False

        while not done:
            # use deterministic action (mean of distribution, no sampling)
            obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(device)
            with torch.no_grad():
                dist, _ = agent.net(obs_t)
                # for discrete: argmax. for continuous: dist.mean
                #deterministic environment
                #if hasattr(dist, "probs"):
                    #action = dist.probs.argmax(dim=-1).item()
                #stochastic environment
                if hasattr(dist, "probs"):
                    action = dist.sample().item()
                else:
                    action = dist.mean.cpu().numpy().flatten()

            obs, reward, terminated, truncated, _ = env.step(action)
            done       = terminated or truncated
            ep_reward += reward

        rewards.append(ep_reward)
        print(f"  episode {ep+1:3d} | reward: {ep_reward:8.2f}")

    # ── summary ──────────────────────────────────────────────────────────────
    print(f"\n[evaluate] mean reward : {np.mean(rewards):.2f}")
    print(f"[evaluate] std  reward : {np.std(rewards):.2f}")
    print(f"[evaluate] min  reward : {np.min(rewards):.2f}")
    print(f"[evaluate] max  reward : {np.max(rewards):.2f}")

    env.close()
    return rewards


def find_latest_checkpoint(checkpoint_dir):
    """Auto-find the most recently saved checkpoint."""
    files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")]
    if not files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    # sort by the step number embedded in the filename
    files.sort(key=lambda f: int(f.split("_")[-1].replace(".pt", "")))
    return os.path.join(checkpoint_dir, files[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="configs/ppo_config.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to a .pt file. If omitted, uses latest in checkpoint_dir.")
    parser.add_argument("--episodes",   type=int, default=10)
    parser.add_argument("--render",     action="store_true",
                        help="Render the environment visually (needs a display)")
    args = parser.parse_args()
    cfg  = load_config(args.config)

    ckpt_path = args.checkpoint or find_latest_checkpoint(cfg["checkpoint_dir"])
    evaluate(cfg, ckpt_path, n_episodes=args.episodes, render=args.render)
