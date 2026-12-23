# COMP 599 Project

To replicate my python environment use: 

```
python -m venv .venv && source .venv/bin/activate   
pip install -r requirements.txt
```
Note the above was not tested, but should theoretically work. 

# Code:

## Objective 1: Player characterization 
Associated files can be found at data_exploration_notebooks. 
- **data_exploration_notebooks/quickstart_bls.ipynb** follows the code provided to play around with BLS api. 
- **data_exploration_notebooks/characterize_task_solution_groups.ipynb** shows a subset of my initial data exploration and ustering based on final solution and simple solution behavior characterizations
- **data_exploration_notebooks/data_exploration_notebooks/solution_clustering.ipynb** shows clustering based on defined behavioral characteristics and the final characterization based on median thresholds

The final characterization definitions:

## Supplementary table

Not part of the final report, it was in one draft so I did not want to delete it.

**Definitions of the four behavior quadrants.** 
$g$: greedy share (fraction of moves that were a best-scoring option). $t$: undo rate plus bad-move share (moves that lower the score). $\tilde{g}$, $\tilde{t}$: training-set medians.

| Quadrant | Definition | Description |
|---|---|---|
| Greedy climber | $g \geq \tilde{g}$, $t < \tilde{t}$ | Taking many high yielding moves, achieving local gain |
| Greedy thinker | $g \geq \tilde{g}$, $t \geq \tilde{t}$ | Revises and plans ahead and identifies optimal move at each step. |
| Explorer | $g < \tilde{g}$, $t \geq \tilde{t}$ | Undoes previous moves or takes a score decreasing move |
| Minimal editor | $g < \tilde{g}$, $t < \tilde{t}$ | Likely thinks ahead in terms of bad moves; does not revise too much. |

## Objective 2: 


