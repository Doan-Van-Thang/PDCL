# PDCL: Priority-aware Dynamic Communication Learning for DA-MAPF

PyTorch implementation of **PDCL** (Priority-aware Dynamic Communication Learning) for solving the **Due-Aware Multi-Agent Path Finding (DA-MAPF)** problem.

📄 **Paper:** "Customer satisfaction optimization in due-aware multi-agent path finding"

---

## 🎯 Overview

**DA-MAPF** extends classical MAPF by adding **soft temporal constraints** (time windows `[et_i, lt_i]`) to maximize **Average Customer Satisfaction (ACS)**.

This repository implements:
- ✅ **DA-CBS**: Optimal search-based algorithm
- ✅ **PDCL**: RL-based algorithm with TP-GDAT communication
- ✅ **Training pipeline** with curriculum learning
- ✅ **Evaluation & benchmarking** tools
- ✅ **Visualization** with videos

---

## 🏗️ System Architecture
```
┌─────────────────────────────────────────────────────────┐
│                    APPLICATION LAYER                     │
│  📓 Notebooks: Training, Evaluation, Comparison          │
│  📊 Visualization: Plots, Videos, Statistics             │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│                   ALGORITHM LAYER                        │
│  🔍 DA-CBS (Optimal)    🤖 PDCL (Learning-based)        │
│  - Search-based         - RL-based                       │
│  - Expert data gen      - Scalable to 70+ agents        │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│                  FOUNDATION LAYER                        │
│  🗺️  DA-MAPF Environment                                │
│  🧭 RRA* Path Planning                                  │
│  📡 TP-GDAT Communication                               │
│  💾 Replay Buffer & Curriculum Learning                 │
└─────────────────────────────────────────────────────────┘
```

---

## 📦 Installation

### Requirements

- Python 3.8+
- PyTorch 1.10+
- CUDA (optional, recommended for training)

### Setup
```bash
# Clone repository
git clone https://github.com/yourusername/pdcl-damapf.git
cd pdcl-damapf

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
```

### Dependencies
```
torch>=1.10.0
numpy>=1.21.0
pyyaml>=5.4.0
matplotlib>=3.4.0
tqdm>=4.62.0
pandas>=1.3.0
seaborn>=0.11.0
```

---

## 📂 Project Structure
```
pdcl-damapf/
├── pdcl/                          # Main package
│   ├── core/                      # Core algorithms
│   │   ├── rra_star.py           # Reverse Resumable A*
│   │   ├── environment.py        # DA-MAPF environment
│   │   └── da_cbs.py             # DA-CBS algorithm
│   │
│   ├── network/                   # Neural networks
│   │   ├── encoder.py            # Observation encoder
│   │   ├── tp_gdat.py            # TP-GDAT communication
│   │   ├── dueling_dqn.py        # Dueling DQN head
│   │   └── pdcl_network.py       # Complete PDCL network
│   │
│   ├── training/                  # Training pipeline
│   │   ├── trainer.py            # Main trainer
│   │   ├── replay_buffer.py      # Prioritized replay
│   │   └── curriculum.py         # Curriculum scheduler
│   │
│   ├── data/                      # Data generation
│   │   ├── map_loader.py         # YAML map loader
│   │   └── scenario_generator.py # Scenario generation
│   │
│   ├── evaluation/                # Evaluation tools
│   │   ├── evaluator.py          # Model evaluation
│   │   ├── benchmark_runner.py   # Benchmark generation
│   │   └── comparison.py         # PDCL vs DA-CBS
│   │
│   ├── visualization/             # Visualization
│   │   ├── plotter.py            # Training curves
│   │   └── video_recorder.py     # Episode videos
│   │
│   └── config.py                  # Configuration
│
├── notebooks/                     # Jupyter notebooks
│   ├── PDCL_01_DataGeneration.ipynb
│   ├── PDCL_02_Training.ipynb
│   ├── PDCL_03_Evaluation.ipynb
│   └── PDCL_04_Comparison.ipynb
│
├── res/                           # Map files
│   ├── warehouse-14-14-2-2-2.yaml
│   ├── warehouse-14-14-2-2-1.yaml
│   ├── warehouse-14-14-3-2-1.yaml
│   ├── random-64-64-10.yaml
│   └── random-64-64-20.yaml
│
├── data/                          # Generated data
│   └── pdcl/
│       ├── scenarios/            # Training scenarios
│       └── test_scenarios/       # Benchmark scenarios
│
├── checkpoints/                   # Model checkpoints
│   └── pdcl/
│
├── logs/                          # Training logs
│   └── plots/
│
├── videos/                        # Episode videos
│   └── training_progress/
│
├── results/                       # Evaluation results
│   └── benchmark/
│
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🚀 Quick Start

### 1️⃣ Generate Training Data
```bash
jupyter notebook notebooks/PDCL_01_DataGeneration.ipynb
```

**What it does:**
- Generates 1000 scenarios per map (3 maps)
- Each scenario has 3 agents with time windows `[et_i, lt_i]`
- Ensures well-formed scenarios (Definition 1: `lt_i ≥ shortest_path_length`)

**Output:** `data/pdcl/scenarios/`

---

### 2️⃣ Train PDCL Model
```bash
jupyter notebook notebooks/PDCL_02_Training.ipynb
```

**What it does:**
- Trains PDCL with **curriculum learning** (easy → medium → hard maps)
- Mixes **RL (70%) + DA-CBS expert data (30%)**
- Uses **D3QN + Prioritized Replay**
- Records training videos every 10k steps

**Training modes:**
- **Full training:** 300K steps (~5 hours on GPU)
- **Quick test:** 10K steps (~30 minutes)

**Output:**
- Checkpoint: `checkpoints/pdcl/final_model.pth`
- Videos: `videos/training_progress/episode_XXXXX.mp4`
- Logs: `logs/plots/training_curves.png`

---

### 3️⃣ Evaluate Trained Model
```bash
jupyter notebook notebooks/PDCL_03_Evaluation.ipynb
```

**What it does:**
- Evaluates model on test scenarios
- Computes: Success Rate, ACS, Episode Length, Collision Rate
- Visualizes customer satisfaction per agent

**Metrics:**
- **Success Rate:** % agents reaching goal within time window
- **ACS:** Average Customer Satisfaction (0-1)
- **Collision Rate:** Collisions per step

**Output:** `results/evaluation_YYYYMMDD_HHMMSS.json`

---

### 4️⃣ Benchmark Comparison (PDCL vs DA-CBS)
```bash
jupyter notebook notebooks/PDCL_04_Comparison.ipynb
```

**What it does:**
- Generates 1000 test scenarios per configuration
- Compares PDCL vs DA-CBS on 4 benchmark maps
- Agent counts: [10, 30, 50, 70]

**For quick test (10 scenarios):**

Edit notebook Cell 2:
```python
AGENT_COUNTS = [10]      # Only 10 agents
NUM_SCENARIOS = 10       # 10 scenarios instead of 1000
```

**Output:**
- `results/benchmark/comparison_table.csv`
- `results/benchmark/acs_comparison.png`
- `results/benchmark/time_comparison.png`

---

## 🧠 Algorithm Details

### DA-CBS (Optimal Search)

**Conflict-Based Search** adapted for DA-MAPF:
- **High-level:** Constraint Tree (CT) search
- **Low-level:** A* with time-awareness
- **Cost function:** Dissatisfaction `(1 - cs_i)` instead of path length
- **Heuristic:** RRA* shortest distance (not Manhattan!)

**Time complexity:** O(2^|M|) - exponential in number of agents

### PDCL (Learning-based)

**Neural Network Architecture:**
```
Observation (6 channels + 3 vectors)
         ↓
Encoder (4 Conv2D + FC layers)
         ↓
TP-GDAT Communication
 - Two-head attention (with/without priority)
 - Priority = congestion / RRA*_distance (Eq. 12)
 - Dynamic attention (query-dependent)
         ↓
Dueling D3QN
 - Value stream V(s)
 - Advantage stream A(s,a)
 - Q(s,a) = V(s) + [A(s,a) - mean(A)]
         ↓
Action (5 directions: up, down, left, right, stay)
```

**Key Features:**

1. **RRA* (Reverse Resumable A*)**
   - Pre-computes shortest distances from goal
   - Used for: heuristic, priority, subgoals
   - O(|V| + |E|) one-time, O(1) queries

2. **TP-GDAT Communication**
   - **Two-tier topology:** 3×3 direct FOV + top-2 priority in 9×9
   - **Priority-aware:** Equation (12): `p_ij = c_j / l_j`
   - **Dynamic attention:** Different rankings per query

3. **Time-aware Reward**
   - Goal reward = `4 × cs_i + 1`
   - Customer satisfaction depends on arrival time vs `[et, lt]`

4. **Curriculum Learning**
   - 3 stages: easy → medium → hard maps
   - Distance curriculum: 5 → 28 (linear)

**Time complexity:** O(|M|) - linear in number of agents

---

## 📊 Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Training** | | |
| Total steps | 300,000 | Full training |
| Learning rate | 1e-4 | Adam optimizer |
| Discount γ | 0.99 | Future reward discount |
| Batch size | 256 | Training batch |
| RL/DA-CBS ratio η | 0.7 | 70% RL, 30% expert |
| **Replay Buffer** | | |
| Buffer size | 20,000 | Experience capacity |
| Priority α | 0.6 | Priority exponent |
| Importance β | 0.4 | IS weight exponent |
| **Exploration** | | |
| ε start | 1.0 | Initial exploration |
| ε end | 0.05 | Final exploration |
| ε decay | 100,000 | Decay steps |
| **Network** | | |
| FOV size | 9×9 | Field of view |
| Hidden dim | 128 | Feature dimension |
| Target update | 1000 | Steps between updates |

---

## 📈 Expected Results

### Training (300K steps)
```
Stage 1 (0-100K):   warehouse-14-14-2-2-2 (easy)
  • Success Rate: 85% → 95%
  • ACS: 0.70 → 0.85

Stage 2 (100K-200K): warehouse-14-14-2-2-1 (medium)
  • Success Rate: 90% → 97%
  • ACS: 0.75 → 0.88

Stage 3 (200K-300K): warehouse-14-14-3-2-1 (hard)
  • Success Rate: 85% → 93%
  • ACS: 0.72 → 0.84
```

### Benchmark (Paper Table 6-9)

| Map | Agents | DA-CBS ACS | PDCL ACS | PDCL Time | Speedup |
|-----|--------|-----------|----------|-----------|---------|
| random-64-64-10 | 10 | 0.7487 | 0.7124 | 0.45s | 67x |
| random-64-64-10 | 30 | 0.7496 | 0.6893 | 1.23s | 98x |
| random-64-64-10 | 50 | 0.7496 | 0.6442 | 1.87s | 150x+ |
| random-64-64-10 | 70 | 0.7402 | 0.5930 | 2.34s | Timeout |
| warehouse-34-34-2-2-1 | 10 | 0.9393 | 0.9187 | 0.38s | 79x |
| warehouse-34-34-2-2-1 | 70 | − (timeout) | 0.7124 | 2.01s | N/A |

**Key Findings:**
- ✅ PDCL is **50-200x faster** than DA-CBS
- ✅ PDCL **scales to 70+ agents** (DA-CBS timeouts)
- ⚠️ PDCL ACS is **~5-10% lower** than optimal DA-CBS
- ✅ Trade-off: Speed + Scalability vs Optimality

---

## 🎬 Visualization

### Training Curves
```python
from pdcl.visualization.plotter import TrainingPlotter

plotter = TrainingPlotter(output_dir='logs/plots')
plotter.plot_training_curves(
    episode_rewards=trainer.episode_rewards,
    episode_success_rates=trainer.episode_success_rates,
    episode_acs=trainer.episode_acs,
    losses=trainer.losses,
    window=100  # Moving average window
)
```

**Output:** `logs/plots/training_curves.png`

### Episode Videos

Training videos automatically recorded every 10,000 steps:
```
videos/training_progress/
  ├── episode_010000.mp4  # Early training
  ├── episode_020000.mp4
  ├── ...
  └── episode_290000.mp4  # Late training
```

**Compare early vs late videos** to see behavior improvement!

---

## 🔧 Troubleshooting

### Common Issues

**1. DA-CBS Timeout on 10 agents**

This should NOT happen. Check:
```python
# In da_cbs.py, ensure:
- Well-formed scenarios (lt_i ≥ shortest_path)
- Correct A* g_cost (timestep, not dissatisfaction)
- Proper edge constraint handling
```

**2. Training NaN loss**
```python
# Fix in trainer.py:
- Clip gradients: torch.nn.utils.clip_grad_norm_(params, 10.0)
- Check reward scale (should be -10 to +5)
- Verify priority buffer (no zero priorities)
```

**3. Low success rate (<80%)**

- Train longer (300K steps full)
- Check reward function weights
- Verify collision detection logic
- Ensure RRA* is used (not Manhattan)

**4. Out of memory**
```python
# Reduce batch size in config.py:
batch_size = 128  # Instead of 256
buffer_size = 10000  # Instead of 20000
```

---

## 📚 Code Examples

### Custom Scenario Evaluation
```python
from pdcl.evaluation.evaluator import PDCLEvaluator
from pdcl.data.scenario_generator import load_scenario

# Load model
evaluator = PDCLEvaluator('checkpoints/pdcl/final_model.pth', device='cuda')

# Load scenario
scenario = load_scenario('data/pdcl/scenarios/warehouse-14-14-2-2-2/scenario_0001.yaml')

# Evaluate with rendering
metrics = evaluator.evaluate_scenario(
    scenario, 
    render=True,
    render_interval=1
)

print(f"Success Rate: {metrics['success_rate']:.1%}")
print(f"ACS: {metrics['average_cs']:.3f}")
print(f"Collisions: {metrics['collision_rate']:.3f}")
```

### Generate Custom Scenarios
```python
from pdcl.data.scenario_generator import ScenarioGenerator

# Create generator
generator = ScenarioGenerator(
    map_path='res/warehouse-14-14-2-2-2.yaml',
    seed=42
)

# Generate 100 scenarios
files = generator.generate_scenarios(
    num_scenarios=100,
    num_agents=5,
    output_dir='data/custom_scenarios',
    min_distance=10,      # Minimum start-goal distance
    et_buffer=1.2,        # et = shortest_path * 1.2
    lt_buffer=2.0         # lt = shortest_path * 2.0
)

print(f"Generated {len(files)} scenarios")
```

### Run DA-CBS
```python
from pdcl.core.da_cbs import run_dacbs_on_scenario

result = run_dacbs_on_scenario(
    scenario=scenario,
    time_limit=120.0
)

if result:
    print(f"✅ Success: ACS={result['acs']:.3f}, Time={result['time']:.2f}s")
    print(f"   Nodes expanded: {result['nodes_expanded']}")
else:
    print("❌ Timeout or failure")
```

---

## 🧪 Testing

### Unit Tests
```bash
# Run all tests
pytest tests/

# Specific test
pytest tests/test_rra_star.py
pytest tests/test_environment.py
pytest tests/test_tp_gdat.py
```

### Test Coverage
```bash
pytest --cov=pdcl tests/
```

---

## 📖 Citation

If you use this code, please cite:
```bibtex
@article{pdcl2024,
  title={Customer satisfaction optimization in due-aware multi-agent path finding},
  author={[Authors]},
  journal={[Journal]},
  year={2024}
}
```

---

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

---

## 🙏 Acknowledgments

- Original CBS algorithm: Sharon et al. (2015)
- PRIMAL framework: Sartoretti et al. (2019)
- Graph Attention Networks: Veličković et al. (2018)

---

## 📞 Contact

- **Issues:** [GitHub Issues](https://github.com/yourusername/pdcl-damapf/issues)
- **Email:** your.email@example.com

---

## 🗺️ Roadmap

- [x] Core DA-CBS implementation
- [x] PDCL network architecture
- [x] Training pipeline with curriculum
- [x] Benchmark evaluation tools
- [x] Visualization and videos
- [ ] Multi-GPU training support
- [ ] Distributed DA-CBS
- [ ] Web demo interface
- [ ] Additional baseline algorithms (SBS, PRIMAL)
- [ ] Large-scale maps (128×128)

---

**Last Updated:** February 2026

**Version:** 1.0.0

---

## ⚡ Quick Commands Cheatsheet
```bash
# Setup
pip install -e .

# Generate data
jupyter notebook notebooks/PDCL_01_DataGeneration.ipynb

# Train (quick test - 10K steps)
jupyter notebook notebooks/PDCL_02_Training.ipynb
# Edit: TRAINING_MODE = 'quick'

# Train (full - 300K steps)
# Edit: TRAINING_MODE = 'full'

# Evaluate
jupyter notebook notebooks/PDCL_03_Evaluation.ipynb

# Benchmark (quick - 10 scenarios)
jupyter notebook notebooks/PDCL_04_Comparison.ipynb
# Edit: NUM_SCENARIOS = 10, AGENT_COUNTS = [10]

# Benchmark (full - 1000 scenarios)
# Edit: NUM_SCENARIOS = 1000, AGENT_COUNTS = [10,30,50,70]

# Check logs
ls logs/plots/
ls videos/training_progress/
ls checkpoints/pdcl/

# View results
cat results/benchmark/comparison_table.csv
```

---

**Happy Path Finding! 🚀🤖**