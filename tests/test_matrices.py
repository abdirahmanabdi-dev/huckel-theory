import jax.numpy as jnp
from huckel.molecule import Molecule
from huckel.matrices import adjacency_matrix, huckel_hamiltonian

def test_benzene_adjacency_matrix():
      benzene = Molecule(
            atoms=["C", "C", "C", "C", "C", "C"],
            edges=[(0, 1), (1, 2), (2, 3),
                  (3, 4), (4, 5), (5, 0)])
      
      expected_matrix = jnp.array([
            [ 0, 1, 0, 0, 0, 1 ],
            [ 1, 0, 1, 0, 0, 0 ],
            [ 0, 1, 0, 1, 0, 0 ],
            [ 0, 0, 1, 0, 1, 0 ],
            [ 0, 0, 0, 1, 0, 1 ],
            [ 1, 0, 0, 0, 1, 0 ]])

      
      actual_matrix = adjacency_matrix(benzene)

      assert jnp.allclose(expected_matrix, actual_matrix), "Adjacency matrix is incorrect"

def test_benzene_hamiltonian(alpha=-5, beta=-1):
        benzene = Molecule(
                  atoms=["C", "C", "C", "C", "C", "C"],
                  edges=[(0, 1), (1, 2), (2, 3),
                        (3, 4), (4, 5), (5, 0)])
        
        H = huckel_hamiltonian(benzene, alpha, beta)
        actual_diagonal = jnp.diag(H)

        expected_diagonal = jnp.full((6,), -5.0)

        assert jnp.allclose(H, H.T)
        assert jnp.allclose(actual_diagonal, expected_diagonal)

