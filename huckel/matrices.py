import jax.numpy as jnp

def adjacency_matrix(molecule):
      n_atoms = molecule.n_atoms
      edges = molecule.edges

      h = jnp.zeros((n_atoms, n_atoms), dtype=jnp.float32)
      for i, j in edges:
            h = h.at[i, j].set(1.0)
            h = h.at[j, i].set(1.0)
      return h

def huckel_hamiltonian(molecule, alpha, beta):
      n_atoms = molecule.n_atoms

      I = jnp.eye(n_atoms, dtype=jnp.float32)
      A = adjacency_matrix(molecule)

      return alpha*I + beta*A