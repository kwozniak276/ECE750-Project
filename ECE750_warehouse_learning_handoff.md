# ECE750 Project — Warehouse Planning and Worker-Driven AI Learning

## 1. Project context

We are developing a repeated economic game for a Responsible AI course project. A platform employs human workers to complete tasks while developing an AI capable of performing the same work. The AI learns from workers' recorded work trajectories, potentially displacing the workers who helped train it. We want to study employment, wages, bargaining over training data, and the platform's trade-off between current productivity and future automation.

The platform chooses worker allocations, wages, and whether to offer ordinary or recording contracts. Workers differ in aptitude and may refuse contracts. The platform can also allocate tasks to AI, incurring a compute cost. The economic model should ultimately use measured AI performance rather than a manually specified learning curve.

## 2. Proposed task environment

Use a simplified warehouse logistics planning problem: a worker moves packages to designated destinations using legal actions (e.g., move, pick up, drop off). Keep the warehouse layout, object identities and goal condition fixed initially, and vary the initial configurations. This permits a fixed-size state encoding and a heuristic that generalizes across initial states.

Assume unit action costs initially. A successful solution is a sequence of legal actions reaching the goal; shorter solutions are better. A fixed search budget prevents the AI from simply exhaustively finding an optimal solution. The environment must be sufficiently challenging for heuristic quality to matter.

## 3. AI learning mechanism

The technical inspiration is Bettker et al. (2024), *Understanding Sample Generation Strategies for Learning Heuristic Functions in Classical Planning*, JAIR 80, 243–271. They train a neural network via supervised regression to approximate the cost-to-goal function:

- `h*(s)`: minimum number of actions required to reach the goal from state `s`.
- `h_theta(s)`: neural network estimate of `h*(s)` from the encoded state.
- The network outputs one nonnegative scalar and is trained with mean squared error.

The paper uses greedy best-first search (GBFS), which expands the frontier state with lowest `h_theta(s)`. For our project, A* with priority `g(s) + h_theta(s)` is another candidate, where `g(s)` is the cost incurred so far. An unrestricted learned heuristic need not be admissible, so A* is not guaranteed to return an optimal solution. Dijkstra (`h = 0`) is a useful baseline but may be intractable in large state spaces.

The paper uses algorithmically generated training samples; our proposed adaptation is to obtain samples primarily from contracted workers' demonstrations.

## 4. Contracts and training data

- **Ordinary contract:** The platform observes the initial state, final outcome, and solution cost, but not the intermediate states or actions. A successful task provides at least an initial-state cost-to-goal estimate.
- **Recording contract:** The platform additionally receives the full trajectory. A successful trajectory `s_0, ..., s_T` yields training pairs `(s_t, T - t)` for every `t = 0, ..., T`.

Crucially, `T - t` is the observed remaining cost along that worker's solution, not necessarily the optimal cost `h*(s_t)`. It is an upper bound on the optimum. Do not compute exact optimal labels for every recorded state: that would remove an important source of variation and require solving the planning problem itself.

Only the platform offers contracts; there is no independent voluntary disclosure mechanism. To make the economic value of recording meaningful, initially restrict the platform from independently generating unlimited training demonstrations. This is a modeling assumption to revisit and justify (e.g., through data generation costs).

## 5. Worker aptitude and training-data value

Workers should be simulated at different, tunable skill levels. Higher aptitude should tend to produce shorter solutions, but should not automatically imply more valuable training data.

There is a natural trade-off:

- Skilled workers may generate more accurate cost-to-goal labels, but fewer samples per completed task.
- Less skilled workers may generate noisier labels, but longer and potentially more diverse trajectories.
- Repeated visits to the same states may reduce the value of additional samples.

Bettker et al. find that both label accuracy and state-space coverage influence learned heuristic performance; perfect labels alone are insufficient when sampling is poorly distributed. Which workers provide the most valuable demonstrations in our environment is an empirical question. Do not hard-code an aptitude-to-learning-benefit function.

## 6. Immediate implementation plan

1. Implement the warehouse environment: state encoding, legal actions, transitions, goal test and randomized initial states.
2. Implement Dijkstra (for small instances and ground-truth evaluation), GBFS and/or A*, with configurable expansion budgets.
3. Develop a tunable simulated worker policy that produces trajectories of varying solution quality. Possible starting points are noisy heuristic-guided search or weighted/budgeted search; the exact worker-generation method is not yet decided. Record executed solution paths, not the internal search tree.
4. Train a small feedforward neural network on recorded state/remaining-cost pairs. Compare ordinary-contract data, full-trajectory data and no-training baselines.
5. Run a preliminary experiment across worker aptitude levels, controlling separately for the number of completed tasks and the number of training samples. Evaluate on held-out initial configurations with a common search budget. Measure completion rate, solution cost, expansions, and optionally wall-clock runtime and heuristic error on small instances.
6. Once this learning relationship is validated, integrate the planner and worker policies into the repeated economic game with wages, contract acceptance, task allocation, AI costs and evolving AI competence.

## Open decisions

Exact warehouse mechanics and scale, worker-generation algorithm, choice of GBFS versus A*, computational budgets, dataset weighting/duplicate handling, and contract payment functions are not finalized. Failed or unfinished trajectories do not provide the same valid remaining-cost labels as completed trajectories; their treatment remains open.

The primary immediate goal is to establish a tractable environment in which worker recordings demonstrably improve a real AI planner, without assuming in advance how worker skill affects training-data value.

## Reference

Bettker, R. V., Minini, P. P., Pereira, A. G., & Ritt, M. (2024). Understanding Sample Generation Strategies for Learning Heuristic Functions in Classical Planning. *Journal of Artificial Intelligence Research*, 80, 243–271.

Authors' implementation: https://github.com/yaaig-ufrgs/NeuralFastDownward-FSM
