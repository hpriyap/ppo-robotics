import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal
import numpy as np

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, continuous=False):
        super().__init__()
        self.continuous = continuous

        # Shared body - both heads benefit from the same learned features
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128),     nn.Tanh(),
        )
        self.actor  = nn.Linear(128, act_dim)  # logits (discrete) or mean (continuous)
        self.critic = nn.Linear(128, 1)         # scalar V(s)

        # Learnable log_std for continuous envs - NOT predicted per-obs, just a global param
        if continuous:
            self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs):
        features = self.shared(obs)
        value = self.critic(features)

        if self.continuous:
            mean = self.actor(features)
            std  = self.log_std.exp().expand_as(mean)
            dist = Normal(mean, std)
        else:
            dist = Categorical(logits=self.actor(features))

        return dist, value

class RolloutBuffer:
    """Stores one full rollout. Gets wiped after every update."""

    def __init__(self):
        self.obs, self.actions, self.log_probs = [], [], []
        self.rewards, self.values, self.dones  = [], [], []

    def store(self, obs, action, log_prob, reward, value, done):
        self.obs.append(obs)
        self.actions.append(action.item() if hasattr(action, 'item') else action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_advantages(self, last_value, gamma=0.99, lam=0.95):
        """GAE — generalised advantage estimation."""
        T          = len(self.rewards)
        advantages = torch.zeros(T)
        gae        = 0.0

        # Walk backwards through the rollout
        for t in reversed(range(T)):
            next_val  = last_value if t == T-1 else self.values[t+1]
            next_done = self.dones[t]
            delta     = self.rewards[t] + gamma * next_val * (1 - next_done) - self.values[t]
            gae       = delta + gamma * lam * (1 - next_done) * gae
            advantages[t] = gae

        returns = advantages + torch.tensor(np.array(self.values), dtype = torch.float32)
        # Normalise advantages — critical for stable training
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages, returns

    def get_tensors(self):
        return (
            torch.FloatTensor(np.array(self.obs)),
            torch.FloatTensor(np.array(self.actions)),
            torch.FloatTensor(np.array(self.log_probs)),
        )

    def clear(self):
        self.__init__()


class PPOAgent:
    def __init__(self, obs_dim, act_dim, cfg):
        self.cfg = cfg
        self.net = ActorCritic(obs_dim, act_dim, cfg["continuous"])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"])
        self.buffer = RolloutBuffer()

    def select_action(self, obs):
        """Called every env step during rollout collection. No gradient needed."""
        with torch.no_grad():
            dist, value = self.net(torch.FloatTensor(obs))
        action   = dist.sample()
        log_prob = dist.log_prob(action)
        return action.numpy(), log_prob.item(), value.item()

    def update(self, last_value):
        """Called once per rollout. Runs K epochs of mini-batch updates."""
        obs, actions, old_log_probs = self.buffer.get_tensors()
        #advantages, returns         = self.buffer.compute_advantages(last_value, **self.cfg)
        advantages, returns = self.buffer.compute_advantages(
            last_value,
            gamma=self.cfg["gamma"],
            lam=self.cfg["lam"],
        )

        dataset = torch.utils.data.TensorDataset(obs, actions, old_log_probs, advantages, returns)
        loader  = torch.utils.data.DataLoader(dataset, batch_size=self.cfg["batch_size"], shuffle=True)

        for _ in range(self.cfg["ppo_epochs"]):
            for obs_b, act_b, old_lp_b, adv_b, ret_b in loader:

                dist, values = self.net(obs_b)
                new_log_prob = dist.log_prob(act_b)

                # --- Core PPO clipped objective ---
                ratio = (new_log_prob - old_lp_b).exp()   # pi_new / pi_old
                clip  = self.cfg["clip_eps"]               # typically 0.2
                surr1 = ratio * adv_b
                surr2 = ratio.clamp(1 - clip, 1 + clip) * adv_b
                actor_loss  = -torch.min(surr1, surr2).mean()

                # Critic: fit value function to actual returns
                critic_loss = (ret_b - values.squeeze()).pow(2).mean()

                # Entropy bonus: discourages premature convergence to deterministic policy
                entropy_loss = -dist.entropy().mean()

                loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss

                self.opt.zero_grad()
                loss.backward()
                # Gradient clipping — prevents catastrophically large updates
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
                self.opt.step()

        self.buffer.clear()  # on-policy: discard everything
