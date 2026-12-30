import jax.numpy as jnp

class Molecule:
      def __init__(self, atoms, edges):
            self.atoms = atoms
            self.n_atoms = len(atoms)
            self.edges = edges
