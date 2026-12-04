# Project 6: Reinforcement Learning

CS-4103 Fundamentals of Machine Learning, University of Tulsa

## What is here

- `assignment/Assignment 6.1.ipynb`, `assignment/Assignment 6.2.ipynb`, and `assignment/Assignment 6.3.ipynb`, the three notebooks you complete. 6.1 compares epsilon-greedy and UCB on a multi-armed bandit. 6.2 runs tabular Q-learning on a small FrozenLake grid world. 6.3, Generalization in RL, runs DQN, a value-based method, and REINFORCE, a policy-based method, on CartPole and LunarLander and compares them.
- `assignment/rl_agents.py`, the module that holds the algorithms and the bandit. All three notebooks import it. Read it, but do not change it.
- `assignment/Project 6 - Reinforcement Learning.pdf`, the project spec. The same PDF is posted on Harvey.

Assignment 6.1 is adapted from [Tutorial 2, Learning to Act: Multi-Armed Bandits](https://compneuro.neuromatch.io/tutorials/W3D4_ReinforcementLearning/student/W3D4_Tutorial2.html), of the Neuromatch Academy Computational Neuroscience course, by Neuromatch Academy (content creators Marcelo G Mattar, Eric DeWitt, Matt Krause, Matthew Sargent, Anoop Kulkarni, Sowmya Parthiban, Feryal Behbahani, and Jane Wang), used under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/), with changes.

This project is adapted from Assignment 4, Reinforcement Learning, of the University of Waterloo CS486/686 Introduction to Artificial Intelligence course (Winter 2026), including its DQN code. The REINFORCE code is adapted from the [PyTorch examples](https://github.com/pytorch/examples/tree/main/reinforcement_learning) (BSD 3-Clause License; the notice is in `rl_agents.py`). The environments come from [Gymnasium](https://gymnasium.farama.org/).

## Running in Colab

Run the notebooks in Google Colab. They do not need a GPU.

- [Assignment 6.1 in Colab](https://colab.research.google.com/github/zacharytgray/fund-ml-project-6/blob/main/assignment/Assignment%206.1.ipynb)
- [Assignment 6.2 in Colab](https://colab.research.google.com/github/zacharytgray/fund-ml-project-6/blob/main/assignment/Assignment%206.2.ipynb)
- [Assignment 6.3 in Colab](https://colab.research.google.com/github/zacharytgray/fund-ml-project-6/blob/main/assignment/Assignment%206.3.ipynb)

After you open a notebook, save your own copy with **File > Save a copy in Drive** and work in that copy. Run the first code cell every time you open the notebook.

## Running on your own computer

Use Python 3.10 or newer.

    pip install -r requirements.txt
    jupyter notebook

LunarLander needs the Box2D physics engine, which `gymnasium[box2d]` installs. If that install fails, install SWIG first (for example `pip install swig`) and try again.

Open the notebooks from the `assignment` folder.

## Working in the notebooks

The algorithms, the environments, the repeated runs, the plots, and the tables are already written. Your job is to fill in the cells that set up each experiment's runs with the settings the spec gives, run the experiments, and write the report.

Fill in each `TODO`. The comment above a `TODO` says what that cell needs.

Import nothing beyond the libraries listed in the import cells.

Run every cell, top to bottom, before you submit.

## Submitting

Submit through Harvey:

- All three notebooks, with all outputs visible. In Colab, download each with **File > Download > Download .ipynb**.
- The report PDF described in the spec.

A notebook with cleared outputs is graded as though the code did not run.
