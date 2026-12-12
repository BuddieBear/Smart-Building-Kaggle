# E-004 · GNN imitation, CPU

Python 3.12.14, NumPy 2.0.2, PyTorch 2.5.1+cpu. Install the official starter kit at the commit in verification.json and its pinned simulator dependencies. Add CPU torch to the same environment or set TORCH_LIB_ROOT to a directory containing torch and its runtime dependencies. Set PYTHONHASHSEED=42 and MPLBACKEND=Agg. From ML-Competition:

    python src/gnn_v1/rollout.py <starter-kit> results/E-004/repeat-smoke 288
    python src/gnn_v1/rollout.py <starter-kit> results/E-004/repeat-full 8640

Verification uses the official environment, action validator, tracker and reward. Runtime includes environment initialization and rollout up to the last step, before exporting CSV. A local 288-step replay from the embedded notebook payload with Python socket connections disabled produced identical reward-component rows. That replay did not exercise the Kaggle gateway. In Kaggle attach the competition data to a private CPU notebook, disable Internet and run the notebook. A saved notebook run is separate from competition submission.

Original GraphNets, SkynetPolicy, feature extraction and ZT base are reused. Integration changes are package layout, checkpoint hash guards, loading PPO settings without constructing its unused neural net, a per-building graph instance and a read-only forward hook. No training or supervisory ROS/TR. Source attribution and license notices ship in src/gnn_v1 and in the notebook.

Graph nodes are zones, AHUs and the hot-water plant. Each zone reads its parent AHU. Each AHU receives its zones' mean and the plant state. The plant receives the mean AHU state. There are 17/28/19 input columns respectively, a tanh encoder of width 64, two synchronous message-passing rounds, and residual heads of width 3/4/3. Imitation targets were the original PPO network's residual means. The package needs PyTorch and NumPy plus the starter kit's pinned simulator dependencies (including Gin, Gymnasium, SciPy, Numba, pandas and protobuf). PyTorch Geometric and RL training libraries are unnecessary for these inference sources.
