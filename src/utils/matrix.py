import numpy as np
from petsc4py import PETSc
from scipy.sparse import csr_matrix
from mosek.fusion import Matrix
from dolfin import as_backend_type


def to_scipy_csr(A):
    A_petsc = as_backend_type(A).mat()
    ai, aj, av = A_petsc.getValuesCSR()
    return csr_matrix((av, aj, ai), shape=(A.size(0), A.size(1)))


def delete_from_csr(mat, row_indices=[], col_indices=[]):
    """
    Remove the rows (denoted by ``row_indices``) and columns (denoted by
    ``col_indices``) from the CSR sparse matrix ``mat``.
    WARNING: Indices of altered axes are reset in the returned matrix.
    """
    if not isinstance(mat, csr_matrix):
        raise ValueError("works only for CSR format -- use .tocsr() first")

    rows = list(row_indices) if row_indices else []
    cols = list(col_indices) if col_indices else []

    if rows and cols:
        row_mask = np.ones(mat.shape[0], dtype=bool)
        row_mask[rows] = False
        col_mask = np.ones(mat.shape[1], dtype=bool)
        col_mask[cols] = False
        return mat[row_mask][:, col_mask]
    elif rows:
        mask = np.ones(mat.shape[0], dtype=bool)
        mask[rows] = False
        return mat[mask]
    elif cols:
        mask = np.ones(mat.shape[1], dtype=bool)
        mask[cols] = False
        return mat[:, mask]
    else:
        return mat


def to_mosek_sparse(A):
    A_coo = A.tocoo()
    return Matrix.sparse(A_coo.shape[0], A_coo.shape[1],
                         A_coo.row, A_coo.col, A_coo.data)


def apply_BC_to_H(H, bcs):
    """Remove Dirichlet-constrained DOF columns from the strain-displacement matrix H."""
    dirich_dof_ind = []
    for bc in bcs:
        dirich_dof_ind += list(bc.get_boundary_values().keys())
    dirich_dof_ind.sort()
    return delete_from_csr(H, col_indices=dirich_dof_ind)
