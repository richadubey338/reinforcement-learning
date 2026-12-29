Reinforcement Learning (RL): Notes and Warehouse Robot Project
A beginner-to-intermediate learning guide and hands-on project for
Google Colab or Kaggle.
Table of Contents
1. What is Reinforcement Learning?
2. RL vs Other Machine Learning
   Types
3. Core Terminology
4. How the RL Loop Works
5. Markov Decision Processes
6. Main RL Algorithm Families
7. Q-Learning Mathematics
8. Project: Warehouse Robot
   Navigation
9. Run the Project in Colab or
   Kaggle
10. Complete Implementation
11. How to Evaluate the Agent
12. Expected Results and
    Troubleshooting
13. Ways to Extend the Project
14. Learning Roadmap
15. Interview Questions and Short
    Answers
16. Glossary
1. What is Reinforcement Learning?
Reinforcement Learning (RL) is a machine learning approach in which
an agent learns how to make decisions by interacting with an
environment. After taking an action, the agent receives feedback in the
form of a reward or penalty. Its objective is to learn a strategy that
maximizes the total expected reward over time.

Think of teaching a dog a trick:
- The dog tries an action.
- A correct action receives a reward.
- An unsuccessful action receives little or no reward.
- With repeated attempts, the dog learns which actions work.
An RL agent learns in a similar trial-and-error manner.
Real-world examples
- Robotics: A robot learns how to navigate or pick up objects.
- Games: An agent learns strategies by playing repeated games.
- Traffic management: An agent learns traffic-light timings to
  reduce waiting.
- Resource allocation: An agent learns how to distribute limited
  resources.
- Recommendation and personalization: Sequential decisions can be
  optimized using feedback, subject to careful reward design.
- Autonomous systems: An agent can learn control policies in a
  simulator.
RL is different from ordinary supervised learning: it is not usually
given a correct action label for every situation. It learns from the
consequences of its actions.
2. RL vs Other Machine Learning Types
  Learning type           Training signal         Example
  Supervised learning     Labeled examples        Predict whether a
transaction is
fraudulent

  Unsupervised learning   Structure in unlabeled  Group customers into
data                    clusters
Reinforcement learning  Rewards from            Learn a route through a
interaction             warehouse
RL is especially useful when decisions affect future states and
outcomes, not just one independent prediction.
3. Core Terminology
  Term                    Meaning                 Warehouse example
  Agent                   Learner or              Warehouse robot
decision-maker          

  Environment             World the agent         Warehouse floor
interacts with          

  State (s)             Current situation       Robot's grid location

  Action (a)            A decision available to Move up, down, left,
the agent               right

  Reward (r)            Feedback after an       +100 for reaching the
action                  goal

  Policy (π)            Strategy for choosing   Choose the action with
actions                 the highest learned
value

  Value function (V(s)) Expected return from a  How promising a
state under a policy    location is

  Q-function (Q(s,a))   Expected return from    How promising moving
taking an action in a   right is here
state                   

  Episode                 One run from a starting One robot navigation
condition to            attempt
termination             

  Return                  Sum of rewards, often   Total reward for a
discounted              route

  Discount factor (γ)   How much future rewards Weight assigned to
matter                  later rewards
Learning rate (α)     Size of each learning   How quickly Q-values
update                  change
4. How the RL Loop Works
1. The agent observes the current state.
2. It selects an action using its current policy.
3. The environment applies the action.
4. The environment returns a reward and the next state.
5. The agent updates what it has learned.
6. The process repeats over many steps and episodes.
In compact form:

state → action → reward + next state → learning update → next action
Exploration vs exploitation
The agent must balance two choices:
- Exploration: Try actions to discover whether they lead to better
  outcomes.
- Exploitation: Choose the action currently believed to be best.
A common method is epsilon-greedy:
- With probability epsilon, select a random action.
- Otherwise, select an action with the highest estimated Q-value.
- Gradually reduce epsilon so the agent explores less as it learns.
A very low epsilon too early can prevent useful exploration. A very high
epsilon throughout training can prevent the agent from consistently
using what it learned.
5. Markov Decision Processes
Many RL problems are modeled as a Markov Decision Process (MDP).

An MDP is commonly described by:

(S, A, P, R, γ)
- S: set of possible states.
- A: set of available actions.
- P: transition dynamics, describing the probability of moving to a
  next state after an action.
- R: reward function.
- γ: discount factor.
Markov property
The Markov property means that the next state depends on the current
state and action, rather than requiring the entire history:

P(S[t+1] | S[t], A[t], history) = P(S[t+1] | S[t], A[t])

The state should contain enough information to make this assumption
reasonable.
6. Main RL Algorithm Families
  Algorithm               Main idea               Typical use
  Q-Learning              Learns action values in Small discrete problems
a table or function
approximator            

  SARSA                   Learns action values    On-policy discrete
using the action        problems
actually selected next  

  DQN                     Uses a neural network   Larger discrete action
to estimate Q-values    spaces

  Policy Gradient         Directly optimizes a    Stochastic policies and
policy                  continuous actions

  Actor-Critic            Learns a policy (actor) More complex control
and value estimate      problems
(critic)                

  PPO                     Uses a clipped policy   Common general-purpose
update for more stable  policy optimization
optimization            
SAC                     Off-policy actor-critic Continuous control
method with an entropy
objective
A useful learning order is:
1. Q-Learning
2. SARSA
3. DQN
4. Policy Gradient and Actor-Critic
5. PPO and SAC
Do not start with an advanced algorithm before understanding states,
actions, rewards, policies, and returns.
7. Q-Learning Mathematics
Q-Learning is a model-free, off-policy algorithm. It learns the
value of taking an action in a state without requiring a known model of
the environment's transition probabilities.

The update equation is:

Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]

Where:
- Q(s,a): current estimate for taking action a in state s.
- α (alpha): learning rate, usually between 0 and 1.
- r: immediate reward.
- γ (gamma): discount factor, usually between 0 and 1.
- s': next state.
- max_a' Q(s',a'): highest estimated next-state action value.
The expression inside the square brackets is the temporal-difference
(TD) error.

For a terminal transition, there is no future value to add:

target = reward

For a non-terminal transition:

target = reward + gamma * max(Q(next_state, all_actions))

Then:

Q[state, action] += alpha * (target - Q[state, action])
Important hyperparameters
  Hyperparameter              Example value Role
  Learning rate (alpha)               0.1 Controls update size
Discount (gamma)                   0.95 Values future rewards
Initial epsilon                       1.0 Starts with substantial exploration
Minimum epsilon                      0.01 Keeps a small amount of exploration
Epsilon decay                       0.995 Reduces exploration gradually
Episodes                            5,000 Number of training attempts

These are starting values, not universal best settings. Tune them for
the environment.
8. Project: Warehouse Robot Navigation
Objective
Train a simulated warehouse robot to navigate from a start cell to a
goal cell while avoiding obstacles. The agent is not given a pre-written
route. It learns a useful route by interacting with the environment and
receiving rewards.
Environment
A 6 × 6 grid:
- S: starting cell (0, 0)
- G: goal cell (5, 5)
- #: obstacle
- .: free cell
The robot can move in four directions:
- Up: (-1, 0)
- Down: (1, 0)
- Left: (0, -1)
- Right: (0, 1)
Reward design
  Event                         Reward
  Reach the goal                  +100
Hit an obstacle                  -10
Attempt to leave the grid         -5
Valid ordinary movement           -1

The step penalty encourages shorter routes. The goal reward makes
reaching the destination valuable. Obstacle and boundary penalties
discourage invalid actions.

Reward design matters: A poorly designed reward can encourage
unintended behavior. Always inspect the learned behavior rather than
assuming that a high training reward means the task is solved.
Tools and requirements
- Python 3
- NumPy
- Matplotlib
- Google Colab or Kaggle Notebook
- No GPU required
- No external dataset required