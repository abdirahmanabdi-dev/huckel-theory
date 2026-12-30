from jax.lax.linalg import eigh

def solve_huckel(H):
      coeffs, energies = eigh(H)
      return coeffs, energies