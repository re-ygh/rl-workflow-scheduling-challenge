# DAQ-TORL reconstruction assumptions

The local author paper gives the 36-dimensional feature groups, reward equations 19 through 27, eligibility rules and Table 7 settings. This reconstruction implements those on the fixed student evaluator.

The paper does not give a code-level order and scaling for all features. Here, data size is outgoing edge volume, level is the longest predecessor chain, critical depth is the longest successor chain, and communication time is the largest incoming transfer duration. Bandwidth is the VM layer's intralayer bandwidth. Task IDs and VM IDs use lexical order for deterministic tie handling. The mask is restored on an empty set. When the single free VM admits urgent work, only urgent pairs are retained. The model uses PyTorch linear-layer default initialization and uniform replay without replacement.

The archived group means and this reconstruction are separate comparators. A replay verifies schedule validity. The reconstruction's fidelity is an empirical question.
