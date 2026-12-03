"""Port of layerMatrix.m: eigenmodes of a layer."""
import numpy as np


def layerMatrix(epsconv, Kx, mu, epszconv=None):
    """[W, V, Lambda] for convolution matrix `epsconv` and normalized Kx (N x N).

    epszconv: convolution matrix of eps_z (default epsconv, isotropic); it enters the TM
    (Ex) block through P: kz^2 = eps_x*(1 - kx^2/eps_z) for a homogeneous uniaxial layer.
    P = [0, mu*I - Kx*inv(epszconv)*Kx; -mu*I, 0], Q = [0, epsconv - Kx^2/mu; -epsconv, 0],
    [W, Lambda^2] = eig(P*Q), Lambda = sqrt(Lambda^2) (principal branch), V = Q*W/Lambda.
    eig follows MATLAB: Hermitian solver for exactly Hermitian P*Q, general solver otherwise.
    Eigenvalues are taken as complex so that sqrt of a negative real gives +i*sqrt(|x|),
    as MATLAB does.
    """
    epsconv = np.asarray(epsconv)
    Kx = np.asarray(Kx)
    epszconv = epsconv if epszconv is None else np.asarray(epszconv)
    N = epsconv.shape[0]
    Z = np.zeros((N, N))
    I = np.eye(N)
    # Kx/epszconv (mrdivide) = solve(epszconv.', Kx.').'
    Kx_over_eps = np.linalg.solve(epszconv.T, Kx.T).T
    P = np.block([[Z, mu * I - Kx_over_eps @ Kx], [-mu * I, Z]])
    Q = np.block([[Z, epsconv - (Kx @ Kx) / mu], [-epsconv, Z]])
    PQ = P @ Q
    if np.array_equal(PQ, PQ.conj().T):
        # MATLAB eig switches to the Hermitian solver when the input is exactly Hermitian
        # (e.g. the real diagonal gap matrix): eigenvalues in ascending order, orthonormal W.
        lam2, W = np.linalg.eigh(PQ)
    else:
        lam2, W = np.linalg.eig(PQ)
    lam2 = lam2.astype(complex)
    W = W.astype(complex)
    # MATLAB sqrt of the diagonal matrix Lambda2 is elementwise (off-diagonal zeros stay 0)
    Lambda = np.diag(np.sqrt(lam2))
    # Q*W/Lambda: mrdivide by a diagonal matrix = column-wise division (MATLAB uses a
    # triangular solve here, which gives Inf/NaN instead of an error if lambda = 0)
    V = (Q @ W) / np.diag(Lambda)[None, :]
    return W, V, Lambda
