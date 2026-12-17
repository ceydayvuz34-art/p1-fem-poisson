# P1 Finite Element Method for the Poisson Equation

Solves -Δu = f on (0,1)² with Dirichlet boundary conditions
using piecewise linear finite elements on a triangular mesh.

## Requirements
```
pip install numpy scipy
```

## Run
```
python p1_fem_poisson.py
```

## Results
The observed convergence order is 2 for the L² error
and 1 for the H¹ seminorm error.

Developed as coursework, with help from an AI assistant (Claude).
