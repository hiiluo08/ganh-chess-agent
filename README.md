# Ganh Chess Agent

**Assignment 2 — Introduction to AI (HK252)**

An AI agent for the Vietnamese board game **Cờ Gánh** (Ganh Chess), implemented using **Minimax search with Alpha-Beta pruning**.

## Game Overview

Cờ Gánh is a traditional Vietnamese two-player strategy board game played on a 5×5 grid. A piece is captured ("gánh") when it is flanked on opposite sides by two enemy pieces along a row, column, or diagonal.

## Project Structure

```
.
├── src/
│   ├── game.py        # Game logic and rules
│   ├── minimax.py     # Minimax with alpha-beta pruning
│   ├── agent.py       # Agent interface
│   ├── encoding.py    # Board encoding utilities
│   ├── mcts.py        # Monte Carlo Tree Search (experimental)
│   └── net.py         # Neural network (experimental)
├── agents/            # Opponent agents for benchmarking
├── submission/        # Final submission files
├── tests/             # Unit tests and tournament scripts
├── training/          # Self-play training pipeline
├── main_1505.py       # Game runner (provided by instructor)
└── random_agent.py    # Baseline random agent
```

## Algorithm

The agent uses **Minimax with Alpha-Beta Pruning**:
- Iterative deepening for time management
- Custom evaluation function based on piece count and positional advantage
- Move ordering to improve pruning efficiency

## How to Run

```bash
# Run a game between two agents
python main_1505.py

# Run tournament tests
python tests/tournament_v1_vs_v2.py
```

## Requirements

```bash
pip install -r submission/requirements.txt
```

## Team

MSSV: 2311997 — 2311805 — 2313488
