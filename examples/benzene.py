import jax.numpy as jnp

from huckel.molecule import Molecule
from huckel.matrices import huckel_hamiltonian
from huckel.solver import solve_huckel

benzene = Molecule(
    atoms=["C", "C", "C", "C", "C", "C"],
    edges=[(0, 1), (1, 2), (2, 3),
           (3, 4), (4, 5), (5, 0)]
)

alpha = -5.0
beta = -1.0

H = huckel_hamiltonian(benzene, alpha, beta)
#print(H)

print("Symmetric:", jnp.allclose(H, H.T))
print("Diagonal:", jnp.diag(H))

coeffs, energies = solve_huckel(H)
#rint(energies)

# coeffs are my eigenvectors so C**T*C=I
I = jnp.eye(benzene.n_atoms, dtype=jnp.float32)

print("Orthonormal:", jnp.allclose(coeffs @ coeffs.T, I, atol=1e-5))
print("Eigenvavlue equation is true:", jnp.allclose(H @ coeffs, coeffs * energies, atol=1e-5))
