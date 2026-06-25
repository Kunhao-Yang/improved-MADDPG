"""
郑州大学学报 2024 论文复现 - 改进的MADDPG（共享Critic网络）
改进版：修复动作映射、奖励引导、观测信息、Critic训练
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import copy
from collections import deque
import random


def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


class ActorNetwork(nn.Module):
    """Actor 网络 - 使用离散动作输出"""
    def __init__(self, obs_dim, n_actions, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs):
        return self.net(obs)

    def get_action(self, obs, noise_eps=0.0):
        logits = self.forward(obs)
        probs = F.softmax(logits, dim=-1)
        if noise_eps > 0:
            # 添加探索噪声
            noise = torch.randn_like(probs) * noise_eps
            probs = probs + noise
            probs = torch.clamp(probs, 0, 1)
            probs = probs / probs.sum()
        dist = torch.distributions.Categorical(probs)
        action = dist.sample().item()
        # 返回 one-hot 动作（方便拼接）
        one_hot = np.zeros(8)
        one_hot[action] = 1
        return action, one_hot

    def evaluate_actions(self, obs, actions_onehot):
        """评估动作：actions_onehot 是 (batch, n_actions) 的 one-hot"""
        logits = self.forward(obs)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        # 从 one-hot 转回索引
        action_idx = torch.argmax(actions_onehot, dim=-1)
        log_probs = dist.log_prob(action_idx)
        entropy = dist.entropy()
        return log_probs, entropy


class CriticNetwork(nn.Module):
    """Critic 网络 - Q(s, a1,...,aN)，多个agent共享"""

    def __init__(self, obs_dim, action_dim, num_agents, hidden_dim=128):
        super().__init__()
        self.num_agents = num_agents
        # 输入：所有agent的观测 + 所有agent的动作
        input_dim = (obs_dim + action_dim) * num_agents
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs_list, action_list):
        """
        obs_list: (num_agents, batch, obs_dim) or (num_agents, obs_dim)
        action_list: (num_agents, batch, action_dim) or (num_agents, action_dim)
        返回: (num_agents, batch, 1) or (num_agents, 1)
        """
        if obs_list[0].dim() == 1:
            # 单样本
            flat = []
            for i in range(self.num_agents):
                flat.append(obs_list[i].unsqueeze(0))
                flat.append(action_list[i].unsqueeze(0))
            x = torch.cat(flat, dim=-1)
            q = self.net(x)  # (1, 1)
            return q.expand(self.num_agents, 1)  # (num_agents, 1)
        else:
            batch_size = obs_list[0].shape[0]
            flat = []
            for i in range(self.num_agents):
                flat.append(obs_list[i])
                flat.append(action_list[i])
            x = torch.cat(flat, dim=-1)  # (batch, (obs_dim+action_dim)*num_agents)
            q = self.net(x)  # (batch, 1)
            return q.expand(self.num_agents, batch_size, 1)  # (num_agents, batch, 1)


class ImprovedMADDPG:
    """改进MADDPG - 共享Critic (Y个agent共享X个Critic)"""

    def __init__(
        self,
        obs_dim,
        num_agents,
        n_actions=8,
        num_shared_critics=1,  # X：共享的Critic数量
        lr_actor=1e-3,
        lr_critic=1e-3,
        gamma=0.95,
        tau=0.01,
        buffer_size=100000,
        batch_size=256,
        hidden_dim=128,
    ):
        self.obs_dim = obs_dim
        self.num_agents = num_agents
        self.n_actions = n_actions
        self.action_dim = n_actions
        self.num_shared_critics = num_shared_critics
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size

        # Actor（所有agent共享参数 - 参数共享的思想）
        self.actor = ActorNetwork(obs_dim, n_actions, hidden_dim)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)

        # Critic（论文核心：共享Critic网络）
        self.critics = [CriticNetwork(obs_dim, self.action_dim, num_agents, hidden_dim)
                        for _ in range(num_shared_critics)]
        self.critics_target = [copy.deepcopy(c) for c in self.critics]
        self.critic_optimizers = [optim.Adam(c.parameters(), lr=lr_critic) for c in self.critics]

        # 经验回放
        self.replay_buffer = deque(maxlen=buffer_size)

        # Agent 到 Critic 的映射
        self.agent_to_critic = [i % num_shared_critics for i in range(num_agents)]

    def store_transition(self, obs_list, actions_onehot, rewards, next_obs_list, done):
        """存储经验"""
        self.replay_buffer.append({
            'obs': [o.copy() for o in obs_list],
            'actions': actions_onehot.copy(),
            'rewards': rewards.copy(),
            'next_obs': [o.copy() for o in next_obs_list],
            'done': done,
        })

    def get_actions(self, obs_list, noise_eps=0.0):
        """获取所有agent的动作（离散）"""
        actions = []
        actions_onehot = []
        with torch.no_grad():
            for obs in obs_list:
                obs_t = torch.FloatTensor(obs)
                a, oh = self.actor.get_action(obs_t, noise_eps)
                actions.append(a)
                actions_onehot.append(oh)
        return np.array(actions), np.array(actions_onehot)

    def update(self):
        """更新网络"""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        batch = random.sample(self.replay_buffer, self.batch_size)
        n = self.batch_size

        # 整理数据
        obs_batch = [np.zeros((n, self.obs_dim), dtype=np.float32) for _ in range(self.num_agents)]
        act_batch = [np.zeros((n, self.action_dim), dtype=np.float32) for _ in range(self.num_agents)]
        rew_batch = [np.zeros((n,), dtype=np.float32) for _ in range(self.num_agents)]
        next_obs_batch = [np.zeros((n, self.obs_dim), dtype=np.float32) for _ in range(self.num_agents)]

        for idx, exp in enumerate(batch):
            for i in range(self.num_agents):
                obs_batch[i][idx] = exp['obs'][i]
                act_batch[i][idx] = exp['actions'][i]
                rew_batch[i][idx] = exp['rewards'][i]
                next_obs_batch[i][idx] = exp['next_obs'][i]

        done = np.array([exp['done'] for exp in batch], dtype=np.float32)

        obs_t = [torch.FloatTensor(o) for o in obs_batch]
        act_t = [torch.FloatTensor(a) for a in act_batch]
        rew_t = [torch.FloatTensor(r).unsqueeze(1) for r in rew_batch]
        next_obs_t = [torch.FloatTensor(o) for o in next_obs_batch]
        done_t = torch.FloatTensor(done).unsqueeze(1)

        # 更新 Critic
        total_critic_loss = 0
        for c_idx in range(self.num_shared_critics):
            critic = self.critics[c_idx]
            critic_target = self.critics_target[c_idx]
            copt = self.critic_optimizers[c_idx]

            with torch.no_grad():
                # next actions from target actor
                next_act_logits = []
                for i in range(self.num_agents):
                    logits = self.actor_target(next_obs_t[i])
                    probs = F.softmax(logits, dim=-1)
                    # 贪心选取
                    greedy = torch.zeros_like(probs).scatter_(1, torch.argmax(probs, dim=-1, keepdim=True), 1.0)
                    next_act_logits.append(greedy)

                # target Q
                target_q_all = critic_target(next_obs_t, next_act_logits)  # (num_agents, batch, 1)

                # TD target: 使用该 Critic 对应的 agent 的 reward
                # 改进：每个 Critic 看到所有 agent 的 reward 的平均
                target_q = target_q_all.mean(dim=0)  # (batch, 1)
                target = rew_t[c_idx].mean(dim=1, keepdim=True)  # (batch, 1)
                # 改进：给 Critic 所有 agent 的 reward
                all_rewards = torch.stack(rew_t, dim=1).mean(dim=1)  # (batch, 1)
                target = all_rewards + self.gamma * (1 - done_t) * target_q

            current_q = critic(obs_t, act_t)  # (num_agents, batch, 1)
            current_q = current_q.mean(dim=0)  # (batch, 1)

            critic_loss = F.mse_loss(current_q, target)
            copt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            copt.step()
            total_critic_loss += critic_loss.item()

        # 更新 Actor
        # 每个 agent 的 actor 根据自己的观测生成动作，其他使用当前 buffer 中的动作
        for i in range(self.num_agents):
            act_for_critic = []
            for j in range(self.num_agents):
                if j == i:
                    # 当前 agent 使用当前 actor 的输出
                    logits = self.actor(obs_t[j])
                    probs = F.softmax(logits, dim=-1)
                    # 使用 soft 输出（保持梯度）
                    act_for_critic.append(probs)
                else:
                    act_for_critic.append(act_t[j].detach())

            c_idx = self.agent_to_critic[i]
            actor_loss = -self.critics[c_idx](obs_t, act_for_critic).mean(dim=0).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()

        # 软更新
        for param, t_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            t_param.data.copy_(self.tau * param.data + (1 - self.tau) * t_param.data)
        for c_idx in range(self.num_shared_critics):
            for param, t_param in zip(self.critics[c_idx].parameters(), self.critics_target[c_idx].parameters()):
                t_param.data.copy_(self.tau * param.data + (1 - self.tau) * t_param.data)

        return total_critic_loss / self.num_shared_critics


# =================== 环境 ===================

DIR_VECTORS = [
    (0, 0),   # 0: stay
    (0, 1),   # 1: up
    (0, -1),  # 2: down
    (1, 0),   # 3: right
    (-1, 0),  # 4: left
    (1, 1),   # 5: up-right
    (1, -1),  # 6: down-right
    (-1, 1),  # 7: up-left
    (-1, -1), # 8: down-left
]


class ImprovedMADDPGEnv:
    """环境 - 适配论文场景的网格搜索"""

    def __init__(self, grid_size=(10, 10), num_uavs=4, num_users=6, max_steps=200):
        self.Lx, self.Ly = grid_size
        self.num_uavs = num_uavs
        self.num_users = num_users
        self.max_steps = max_steps
        self.n_actions = 8

    def reset(self):
        self.step_count = 0

        # 用户位置
        self.user_pos = np.random.uniform(0, self.Lx, size=(self.num_users, 2))
        self.user_found = [False] * self.num_users
        self.user_dirs = np.random.randint(1, 9, size=self.num_users)

        # 无人机位置（随机）
        self.uav_pos = np.random.uniform(0, self.Lx, size=(self.num_uavs, 2))
        self.uav_visited = np.zeros(self.num_uavs)

        self.coverage = np.zeros((self.Lx, self.Ly), dtype=np.int32)

        return self._get_obs()

    def step(self, actions_idx):
        """actions_idx: (num_uavs,) 每个元素 0~7"""
        self.step_count += 1
        rewards = np.zeros(self.num_uavs)

        # 移动用户
        for i in range(self.num_users):
            if not self.user_found[i]:
                self.user_dirs[i] = np.random.randint(1, 9)
                dx, dy = DIR_VECTORS[self.user_dirs[i]]
                self.user_pos[i] += np.array([dx * 0.3, dy * 0.3])  # 连续移动
                self.user_pos[i] = np.clip(self.user_pos[i], 0, self.Lx - 1)

        # 移动无人机
        for i in range(self.num_uavs):
            dx, dy = DIR_VECTORS[actions_idx[i]]
            speed = 0.8
            new_pos = self.uav_pos[i] + np.array([dx * speed, dy * speed])
            in_bounds = True

            if np.any(new_pos < 0) or np.any(new_pos >= self.Lx):
                in_bounds = False
                rewards[i] -= 3.0
            else:
                self.uav_pos[i] = new_pos
                self.uav_visited[i] += 1
                # 覆盖奖励
                gx, gy = int(new_pos[0]), int(new_pos[1])
                if 0 <= gx < self.Lx and 0 <= gy < self.Ly:
                    if self.coverage[gx, gy] == 0:
                        rewards[i] += 0.3  # 探索新格子的奖励
                    self.coverage[gx, gy] += 1

        # 搜索用户
        for i in range(self.num_uavs):
            for u_idx in range(self.num_users):
                if self.user_found[u_idx]:
                    continue
                dist = np.linalg.norm(self.uav_pos[i] - self.user_pos[u_idx])
                if dist < 1.0:  # 近距离视为搜索到
                    self.user_found[u_idx] = True
                    rewards[i] += 10.0  # 发现用户的高额奖励
                elif dist < 5.0:
                    # 距离引导奖励
                    rewards[i] += 0.1 * (1 - dist / 5.0)

        # 碰撞惩罚
        for i in range(self.num_uavs):
            for j in range(i + 1, self.num_uavs):
                dist = np.linalg.norm(self.uav_pos[i] - self.uav_pos[j])
                if dist < 0.5:
                    rewards[i] -= 5.0
                    rewards[j] -= 5.0

        # 能量惩罚
        rewards -= 0.2

        done = (self.step_count >= self.max_steps) or (sum(self.user_found) >= self.num_users)
        return self._get_obs(), rewards, done, {}

    def _get_obs(self):
        """观测：位置 + 相对距离 + 已搜索信息"""
        obs_list = []
        for i in range(self.num_uavs):
            obs = []
            for j in range(self.num_uavs):
                # 归一化位置
                obs.append(self.uav_pos[j][0] / self.Lx)
                obs.append(self.uav_pos[j][1] / self.Ly)
                # 相对于其他agent的偏移
                diff = self.uav_pos[j] - self.uav_pos[i]
                obs.append(diff[0] / self.Lx)
                obs.append(diff[1] / self.Ly)
            # 全局信息
            obs.append(sum(self.user_found) / self.num_users)
            obs.append(self.step_count / self.max_steps)
            obs_list.append(np.array(obs, dtype=np.float32))
        return obs_list


def train(env, agent, num_episodes=100, verbose=True):
    episode_rewards = []
    episode_found = []

    for episode in range(num_episodes):
        obs_list = env.reset()
        ep_reward = np.zeros(env.num_uavs)
        noise_eps = max(0.5 * (1 - episode / num_episodes), 0.05)

        for step in range(env.max_steps):
            actions, actions_onehot = agent.get_actions(obs_list, noise_eps)
            next_obs, rewards, done, _ = env.step(actions)

            agent.store_transition(obs_list, actions_onehot, rewards, next_obs, done)
            ep_reward += rewards
            obs_list = next_obs
            if done:
                break

        loss = agent.update()

        episode_rewards.append(np.mean(ep_reward))
        episode_found.append(sum(env.user_found))

        if (episode + 1) % 10 == 0:
            avg_r = np.mean(episode_rewards[-10:])
            avg_f = np.mean(episode_found[-10:])
            print(f"Ep {episode+1}/{num_episodes} | "
                  f"AvgReward: {avg_r:.2f} | "
                  f"AvgFound: {avg_f:.1f}/{env.num_users} | "
                  f"Loss: {loss:.4f} | "
                  f"Noise: {noise_eps:.3f}")

    return episode_rewards, episode_found


if __name__ == "__main__":
    set_seed(42)

    env = ImprovedMADDPGEnv(
        grid_size=(10, 10),
        num_uavs=4,
        num_users=6,
        max_steps=200,
    )

    env.reset()
    obs_dim = env._get_obs()[0].shape[0]
    print(f"观测维度: {obs_dim}, 动作数: {env.n_actions}, 智能体数: {env.num_uavs}")

    agent = ImprovedMADDPG(
        obs_dim=obs_dim,
        num_agents=env.num_uavs,
        n_actions=env.n_actions,
        num_shared_critics=1,  # X=1：所有agent共享1个Critic
        lr_actor=1e-3,
        lr_critic=1e-3,
        gamma=0.95,
        tau=0.01,
        batch_size=128,
        hidden_dim=128,
    )

    print("\n开始训练...")
    rewards, found = train(env, agent, 100)

    print(f"\n训练完成！最后10轮平均: 奖励={np.mean(rewards[-10:]):.2f}, "
          f"搜索={np.mean(found[-10:]):.1f}/{env.num_users}")

    # 评估
    print("\n评估...")
    eval_found = []
    for eval_ep in range(10):
        obs_list = env.reset()
        for step in range(env.max_steps):
            actions, _ = agent.get_actions(obs_list, noise_eps=0.0)
            obs_list, rewards, done, _ = env.step(actions)
            if done:
                break
        eval_found.append(sum(env.user_found))
    print(f"评估结果: 平均搜索到 {np.mean(eval_found):.1f}/{env.num_users}")
