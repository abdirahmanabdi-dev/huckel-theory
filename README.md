# Hückel Theory

My take on a Python implementation of **Hückel Molecular Orbital (HMO) theory**, built using JAX.

This project initially started with a one-word challenge in my quantum mechanics textbook: build a Hückel theory solver. We learnt how to solve these systems algebraically, working through the theory with a number of simplifying assumptions.

As I've developed this project, I've come to appreciate how we can embrace **matrices and graph theory** to build a more general program, capable of handling different molecular connectivity and a wider range of systems.

The aim is to explore molecular electronic structure through linear algebra and computational chemistry. It's also a learning exercise for myself, with the goal of developing a deeper understanding of the mathematics and computational methods behind molecular orbital theory.

## Current Features

- Molecular representation using atomic connectivity and edges.
- Adjacency matrix construction.
- Hückel Hamiltonian construction
- Molecular orbital energies and coefficients using symmetric eigendecomposition.
- Automated tests using pytest.

