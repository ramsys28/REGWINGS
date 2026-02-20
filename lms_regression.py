import numpy as np

def lms_regression(
    X,
    refdata,
    M=3,
    mu=2e-4,
    return_history=False,
    verbose=False,
):
    """
    LMS adaptive regression for artifact correction (MATLAB lms_regression port).

    Parameters
    ----------
    X : array, shape (deeg, N)
        Input data (e.g., EEG channels).
    refdata : array, shape (dref, N)
        Reference signals (e.g., EOG channels).
    M : int
        Order (number of taps) of the adaptive FIR regression filter.
    mu : float
        LMS learning rate (step size).
    return_history : bool
        If True, return Hout (weights over time) with shape (M*dref, deeg, N).
    verbose : bool
        Print progress.

    Returns
    -------
    Y : array, shape (deeg, N)
        Artifact-corrected output (equals e0 at i>=M-1; zeros before that).
    H : array, shape (M*dref, deeg)
        Final filter weights.
    Hout : array, shape (M*dref, deeg, N)   (only if return_history=True)
        Weight evolution over time (H after update at each sample index, as in MATLAB).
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
    Y = np.zeros((deeg, N), dtype=float)

    Hout = None
    if return_history:
        Hout = np.zeros((p, deeg, N), dtype=float)
        # MATLAB sets first M-1 slices to zeros(H) (already zeros)

    if verbose:
        print("(lms_regression) ", end="", flush=True)

    # MATLAB loop: for i = M:Leeg (1-based)
    # Python: i = M-1 .. N-1 (0-based)
    for i in range(M - 1, N):
        # Build regressor r:
        # MATLAB: r = Xref(:, i:-1:(i-M+1)); r = reshape(r', M*dref, 1);
        r_block = refdata[:, i - M + 1 : i + 1][:, ::-1]  # (dref, M)
        r = r_block.T.reshape(p, 1)                       # (p, 1)

        # Predicted artifact component (vector over EEG channels)
        # MATLAB: eupdate = r' * H
        eupdate = (r.T @ H).reshape(-1)                   # (deeg,)

        if np.any(np.abs(eupdate) > OVERFLOW):
            raise FloatingPointError("Algorithm became unstable (overflow).")

        # Error (artifact-corrected sample)
        # MATLAB: e0 = X(:,i)' - eupdate
        e0 = X[:, i] - eupdate                            # (deeg,)

        # Weight update
        # MATLAB: H = H + mu * r * e0
        H = H + mu * (r @ e0.reshape(1, -1))              # (p, deeg)

        # MATLAB stores Hout AFTER update: Hout(:,:,i) = H
        if return_history:
            Hout[:, :, i] = H

        # Output sample
        # MATLAB: Y(:,i) = e0
        Y[:, i] = e0

        if verbose and N >= 10 and (i + 1) % max(1, (N // 10)) == 0:
            print(".", end="", flush=True)

    if verbose:
        print("[OK]")

    return (Y, H, Hout) if return_history else (Y, H)
