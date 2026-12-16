"""
Matrix with T phases stored as one CSR sparsity pattern shared by all phases,
used by the periodic state-space systems of SsrFilterData.
"""
import numpy as np
import scipy.sparse

from iteras import cpuArray


class PeriodicSparseMatrix:
    """
    A matrix with T phases (one value per phase for each element), stored as one
    CSR sparsity pattern shared by all phases and one row of values per phase:

    - indptr (rows + 1,), indices (nnz,): the CSR pattern, as in scipy.sparse;
    - data (T, nnz): the values, float64.

    An element is in the pattern if it is non-zero in at least one phase; it is
    an explicit zero in the other phases. T = 1 for a time-invariant matrix.
    """
    def __init__(self, shape, indptr, indices, data):
        self.shape = tuple(int(n) for n in shape)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.data = np.asarray(data, dtype=np.float64)
        if len(self.shape) != 2 or self.indptr.shape != (self.shape[0] + 1,):
            raise ValueError(f"indptr must have {self.shape[0] + 1} elements for shape {self.shape}, "
                             f"got {self.indptr.shape}")
        if self.data.ndim != 2 or self.data.shape[1] != self.indices.size or self.data.shape[0] < 1:
            raise ValueError(f"data must have shape (T, {self.indices.size}) with T >= 1, "
                             f"got {self.data.shape}")
        if self.indptr[0] != 0 or self.indptr[-1] != self.indices.size or np.any(np.diff(self.indptr) < 0):
            raise ValueError("indptr must start at 0, be non-decreasing and end at the number of elements")
        if self.indices.size and (self.indices.min() < 0 or self.indices.max() >= self.shape[1]):
            raise ValueError(f"indices must be between 0 and {self.shape[1] - 1}")

    @classmethod
    def from_matrices(cls, matrices):
        """From a list of T 2D matrices of equal shape (numpy, cupy or scipy.sparse), one per phase."""
        mats = []
        for m in matrices:
            if not scipy.sparse.issparse(m):
                m = np.asarray(cpuArray(m))
                # csr_matrix() would silently turn a 1D array into a (1, k) matrix
                if m.ndim != 2:
                    raise ValueError(f"Each phase must be a 2D matrix, got an array with {m.ndim} "
                                     f"dimensions. A matrix written as a nested list is read as a "
                                     f"list of phases: pass it as a numpy array.")
            mats.append(scipy.sparse.csr_matrix(m, dtype=np.float64))
        shapes = {m.shape for m in mats}
        if len(shapes) != 1:
            raise ValueError(f"All phases must have the same shape, got {sorted(shapes)}")
        shape = mats[0].shape
        # Common pattern: non-zero in at least one phase (a sum of absolute values cannot cancel)
        union = abs(mats[0])
        for m in mats[1:]:
            union = union + abs(m)
        union = scipy.sparse.csr_matrix(union)
        union.eliminate_zeros()
        union.sort_indices()
        rows = np.repeat(np.arange(shape[0]), np.diff(union.indptr))
        data = np.zeros((len(mats), union.nnz))
        if union.nnz > 0:
            for t, m in enumerate(mats):
                data[t] = np.asarray(m[rows, union.indices]).ravel()
        return cls(shape, union.indptr, union.indices, data)

    @property
    def n_phases(self):
        return self.data.shape[0]

    def phase(self, t):
        """The matrix of phase t, as a scipy.sparse CSR matrix (a copy: changing it does not change
        this object, whose phases must keep the same pattern and the checks of SsrFilterData)."""
        return scipy.sparse.csr_matrix((self.data[t], self.indices, self.indptr), shape=self.shape,
                                       copy=True)

    def to_dense(self, t):
        """The matrix of phase t, as a dense numpy array."""
        return self.phase(t).toarray()
