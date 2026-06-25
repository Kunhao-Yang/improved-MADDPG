# Improved-MADDPG: Lightweight Multi-Agent RL with Shared Critic

This repository implements an improved version of **MADDPG** (Multi-Agent Deep Deterministic Policy Gradient) with a **shared critic** architecture for multi-UAV search in grid environments.

## Background

Based on the paper:

> **"基于深度强化学习的空中基站部署优化算法"**
> (Aerial Base Station Deployment Optimization Based on Deep Reinforcement Learning)
> Zhang Bo, Yang Kunhao, Li Junfeng
> Journal of Zhengzhou University (Natural Science Edition), Vol.56 No.4, July 2024

## Improved-MADDPG vs Standard MADDPG

| Aspect | Standard MADDPG | Improved-MADDPG (This Work) |
|--------|----------------|---------------------------|
| Critic Architecture | Each agent has its own critic (N critics total) | All agents share one critic (1 critic total) |
| Scalability | N critics → parameter count grows linearly with agents | Fixed critic size, good scalability |
| Computational Cost | Higher (N backward passes per update) | Lower (1 backward pass per update) |
| Convergence | Varies per agent; may diverge with many agents | Single global value estimate, more stable |
| Implementation | Complex (multiple target networks) | Simpler (single target network) |

### Key Innovation

The standard MADDPG uses a separate critic for each agent, which can be summarized as:

```
Critic for agent i: Q_i(o_1, o_2, ..., o_N, a_1, a_2, ..., a_N) → V_i
```

This requires N separate critics and N target networks. As the number of agents grows, both memory and computation increase linearly.

**Improved-MADDPG** shares a single critic across all agents:

```
Shared Critic: Q(o_1, o_2, ..., o_N, a_1, a_2, ..., a_N) → V_shared
```

This single critic:
1. Takes all agents' observations and actions as input
2. Outputs a single centralized value estimate
3. Is used as the baseline for all agents' policy updates
4. Requires only one critic update per training step

## File Structure

```
code/improved-maddpg/
├── improved_maddpg.py    # Algorithm implementation + environment
└── README.md             # This file
```

## Environment: UAV Search Grid

- **Grid**: 10×10 discrete grid (representing search area)
- **Agents**: 4 UAVs searching for ground users
- **Users**: 6 mobile ground users (random movement)
- **Observations**: Positions of all UAVs, relative distances
- **Actions**: 8 movement directions (stay, up, down, left, right, diagonals)

### Reward Design
- **+10.0**: User found (close enough to target)
- **+0.3**: Exploring a new grid cell
- **+0.1 × (1 - d/5.0)**: Distance-guided reward (closer to user)
- **-0.2**: Per-step energy penalty
- **-3.0**: Out of bounds penalty
- **-5.0**: Collision penalty (UAV too close to another UAV)

## Quick Start

```bash
python improved_maddpg.py
```

This will train the Improved-MADDPG agent for 100 episodes.

### Key Parameters (from config)
| Parameter | Value |
|-----------|-------|
| Grid size | 10×10 |
| Number of UAVs (N) | 4 |
| Number of users (M) | 6 |
| Max steps per episode | 200 |
| Training episodes | 100 |
| Actor learning rate | 0.001 |
| Critic learning rate | 0.001 |
| Discount factor (γ) | 0.95 |
| Soft update rate (τ) | 0.01 |
| Batch size | 128 |
| Hidden dimension | 128 |

## Notes
- CPU-only (no GPU required)
- Uses PyTorch and requires only basic dependencies
- Built on top of the off-policy MARL framework
