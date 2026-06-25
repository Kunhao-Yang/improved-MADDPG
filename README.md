# Improved-MADDPG: Lightweight Multi-Agent RL with Shared Critic

This repository implements an improved version of **MADDPG** (Multi-Agent Deep Deterministic Policy Gradient) with a **shared critic** architecture for multi-UAV communication coverage in disaster scenarios.

## Background

Based on the paper:

> **"基于深度强化学习的空中基站部署优化算法"**
> (Aerial Base Station Deployment Optimization Based on Deep Reinforcement Learning)
> Zhang Bo, Yang Kunhao, Li Junfeng
> Journal of Zhengzhou University (Natural Science Edition), Vol.56 No.4, July 2024

## Improved-MADDPG vs Standard MADDPG

| Aspect | Standard MADDPG | Improved-MADDPG (This Work) |
|--------|----------------|-----------------------------|
| Critic Architecture | Each agent has its own critic (N critics) | All agents share X critics (X << N) |
| Scalability | N critics → parameter count grows linearly | Fixed small critic count, scalable |
| Computational Cost | Higher (N backward passes per update) | Lower (X backward passes per update) |
| Training Stability | Varies per agent | Single global Q estimate, faster convergence |
| Implementation | Complex (multiple target networks) | Simpler (fewer target networks) |

### Key Innovation

Standard MADDPG uses a separate critic for each agent:
```
Critic for agent i: Q_i(o_1,...,o_N, a_1,...,a_N) → V_i
```

**Improved-MADDPG** shares a small number of critics across Y agents (X << Y):
```
Shared Critic: Q(o_1,...,o_N, a_1,...,a_N) → V_shared
```

For this implementation: Y=4 agents share X=1 critic (4× parameter reduction).

## Environment: UAV Communication Coverage (Disaster Scenario)

- **Region**: 1000m × 1000m post-disaster area
- **UAVs (N)**: 4 drones acting as aerial base stations
- **Users (M)**: 20 ground users needing communication coverage
- **Detection Range (Dth)**: 300m (horizontal distance threshold)
- **Action Space**: Continuous velocity [vx, vy] ∈ [-Vmax, Vmax]
- **Observation**: All user positions + all UAV positions (normalized)

### Reward Design
- **Coverage reward** (α|qₙ|): 0.5 per covered user
- **Discovery reward** (βpₙ): 3.0 per newly discovered user
- **Connectivity penalty** (c_dis): -2.0 if UAVs exceed 80% max distance
- **Distance guidance**: Per-agent reward based on distance to nearest uncovered user
- **Boundary penalty**: -1.0 near map edges

### Training Performance

- **Convergence**: Reward stabilizes within ~30 episodes
- **Coverage**: ~75% of users found (14-15/20 on average)
- **Training steps**: 300 episodes, 200 steps each

## Quick Start

```bash
python improved_maddpg.py
```

### Key Parameters
| Parameter | Value |
|-----------|-------|
| Grid size | 1000m × 1000m |
| Number of UAVs (N) | 4 |
| Number of users (M) | 20 |
| Detection range (Dth) | 300m |
| Max steps per episode | 200 |
| Training episodes | 300 |
| Shared critics (X) | 1 |
| Actor learning rate | 1e-3 |
| Critic learning rate | 1e-3 |
| Discount factor (γ) | 0.95 |
| Soft update rate (τ) | 0.01 |
| Batch size | 256 |
| Initial noise std | 0.8 |
| Noise decay | 0.999 |

## File Structure

```
├── improved_maddpg.py    # Complete implementation (environment + algorithm)
├── training_results.png  # Training curves (generated after run)
└── README.md             # This file
```

## References

1. Lowe, R., et al. "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments." NeurIPS 2017.
2. Zhang, B., Yang, K., Li, J. "Aerial Base Station Deployment Optimization Based on Deep Reinforcement Learning." Journal of Zhengzhou University, 2024.
