from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from .networks import QNetwork

@dataclass
class DQNOutputs:
    loss: float

class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, lr: float, gamma: float, device: torch.device):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.gamma = float(gamma)
        self.device = device

        self.q = QNetwork(obs_dim, n_actions).to(device)
        self.q_target = QNetwork(obs_dim, n_actions).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.optim = torch.optim.Adam(self.q.parameters(), lr=float(lr))

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float) -> int:
        if np.random.rand() < float(epsilon):
            return int(np.random.randint(0, self.n_actions))
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        qvals = self.q(x)
        return int(torch.argmax(qvals, dim=1).item())

    def update(self, batch, grad_clip_norm: float) -> DQNOutputs:
        obs = torch.tensor(batch.obs, dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch.actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.tensor(batch.rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_obs = torch.tensor(batch.next_obs, dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch.dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_pred = self.q(obs).gather(1, actions)

        with torch.no_grad():
            q_next = self.q_target(next_obs).max(dim=1, keepdim=True).values
            q_tgt = rewards + self.gamma * q_next * (1.0 - dones)

        loss = F.smooth_l1_loss(q_pred, q_tgt)

        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), max_norm=float(grad_clip_norm))
        self.optim.step()

        return DQNOutputs(loss=float(loss.item()))

    def sync_target(self) -> None:
        self.q_target.load_state_dict(self.q.state_dict())
