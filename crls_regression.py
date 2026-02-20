import numpy as np

def crls_regression(X, refdata, M=3, lam=0.999, sigma=0.01, return_history=False, verbose=False):
    """
    Conventional Recursive Least Squares (CRLS) adaptive regression for artifact correction.

    Parameters
    ----------
    X : array, shape (deeg, N)
        Input data (e.g., EEG channels).
    refdata : array, shape (dref, N)
        Reference signals (e.g., EOG channels).
    M : int
        Order (number of taps) of the adaptive FIR regression filter.
    lam : float
        Forgetting factor (lambda).
    sigma : float
        Initialization parameter (MATLAB code uses invR = I / sigma).
    return_history : bool
        If True, return Hh (weights over time) with shape (M*dref, deeg, N).
    verbose : bool
        Print progress.

    Returns
    -------
    Y : array, shape (deeg, N)
        Artifact-corrected output.
    H : array, shape (M*dref, deeg)
        Final filter weights.
    Hh : array, shape (M*dref, deeg, N)   (only if return_history=True)
        Weight evolution over time (H before update at each sample index).
    """
    OVERFLOW = 1e12

    X = np.asarray(X, dtype=float)
    refdata = np.asarray(refdata, dtype=float)

    deeg, N = X.shape
    dref, Nref = refdata.shape
    if N != Nref:
        raise ValueError("Input X and refdata must have the same length (same N).")
    if M < 1 or M > N:
        raise ValueError("M must be in [1, N].")

    p = M * dref  # regressor length

    # Initialization (matches MATLAB)
    H = np.zeros((p, deeg), dtype=float)
    invR = np.eye(p, dtype=float) / sigma
    Y = np.zeros((deeg, N), dtype=float)

    Hh = None
    if return_history:
        Hh = np.zeros((p, deeg, N), dtype=float)
        # MATLAB sets first M-1 slices to zeros(H)
        # (they also replicate H, which is all zeros anyway)

    if verbose:
        print("(crls_regression) ", end="", flush=True)

    # Main loop: MATLAB i = M:Leeg (1-based). Here i = M-1 .. N-1 (0-based).
    for i in range(M - 1, N):
        # Build regressor r by stacking M lags of all ref channels:
        # MATLAB: r = Xref(:, i:-1:(i-M+1)); r = reshape(r', M*dref, 1);
        r_block = refdata[:, i - M + 1 : i + 1][:, ::-1]     # (dref, M), reversed in time
        r = r_block.T.reshape(p)                             # (p,)
        r_col = r.reshape(-1, 1)                             # (p, 1)

        # Gain vector
        invR_r = invR @ r_col                                # (p, 1)
        denom = lam + float(r_col.T @ invR_r)                # scalar
        K = invR_r / denom                                   # (p, 1)

        # A priori error across all EEG channels (vector length deeg)
        # MATLAB: e0 = X(:,i)' - r'*H
        y_hat_prior = (r @ H)                                # (deeg,)
        e0 = (X[:, i] - y_hat_prior)                         # (deeg,)

        if return_history:
            Hh[:, :, i] = H

        # Weight update (outer product): H = H + K * e0
        H = H + K @ e0.reshape(1, -1)                        # (p, deeg)

        # invR update:
        # MATLAB: invR = (1/lambda)*invR-(1/lambda)*K*r'*invR;
        invR = (invR - (K @ (r_col.T @ invR))) / lam

        # Updated estimate and corrected output
        Xupdate = (r @ H)                                    # (deeg,)
        Y[:, i] = X[:, i] - Xupdate

        if np.any(np.abs(Xupdate) > OVERFLOW):
            raise FloatingPointError("Algorithm became unstable (overflow).")

        if verbose and N >= 10 and (i + 1) % max(1, (N // 10)) == 0:
            print(".", end="", flush=True)

    if verbose:
        print("[OK]")

    return (Y, H, Hh) if return_history else (Y, H)
