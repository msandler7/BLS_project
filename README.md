# COMP 599 Project
The goal of the project is to simulate player behavior. 

To replicate my python environment use: 

```
python -m venv .venv && source .venv/bin/activate   
pip install -r requirements.txt
```
Note the above was not tested, but should theoretically work. 

# Code:
Please note, a substantial code (very vague data exploration, familiarization with database, trying to understand BLS API) was not submitted as it was irrelevant to the final project. 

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
Design of general agent, class specific agent, and evaluations. 
- **tools_and_environment.py** : This is a key file, it had many versions so the notebooks mostly depend on the current version (except for one noted case). This file has all the tools necessary for evaluation, dataset construction and evaluation. It also defines the BLSenv which represents a game state.
- **agent_experiment_notebooks/basic_agent_setup_notebook.ipynb** An initial test of behavioral cloning agent set up against a fully random agent. Mostly for defining necessary function. **NOTE** this was not tested with most recent file updates, and as such might produce minor bugs when run.
- **agent_experiment_notebooks/routing_agents.ipynb** Training set up. Train/test/validation split set up. This is where all the finalized training of both global and expert agent occurs.  Evaluation of validation set and saving the weights.  **NOTE** this was not tested with most recent file updates, and as such might produce minor bugs when run, rerunning would take very substantial time
- **agent_experiment_notebooks/clean_evaluation.ipynb** Reevaluates global and routed agents on test set, loading agents from file. Further analyses described in objective 3.
- **agents/random_agent.py** Defines an agent that uniformly at random chooses the best next move
- **agents/behavior_cloning_agent.py** Defines a conditional logit agent that chooses the next best move by sampling from the softmax of learned utilities. This model is used to train the exports and the global agent.

## Objective 3: 
Design of mixing agents and final evaluations:
- **agent_experiment_notebooks/mixing_agents.ipynb** Fits EM on training data, evaluates mixed agents in terms of next mvoe prediction and rollouts.  
- **agent_experiment_notebooks/clean_evaluation.ipynb** Compares both mixed agents, class based agents, and global agents on individual players. It first tunes them on n-1 games of a player and assesses on the final nth game. This also compares in more detail agent versus player behavior.
- **agents/mixture_agent.py** The actual mixture agent: policy is weighted sum of experts with learned weights. 

## AI USAGE disclosure: 
Much code was written with the help of Sonnet 5.5 and 5.6, and built in VS code autocomplete. I acknowledge I am responsible for all submitted code. Design decisions were entirely my own unless explicetly specified in the file. This is described in more detail in the submitted report. 

Hope this helps!

