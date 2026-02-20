import numpy as np

def hinfew_regression(
    X,
    refdata,
    M=3,
    eta=5e-3,
    eps=1.5,
    lam=0.99,
    return_history=False,
    verbose=False,
):
    """
    H-infinity exponentially weighted (EW) adaptive regression (MATLAB hinfew_regression port).

    Parameters
    ----------
    X : array, shape (deeg, N)
        Input data (e.g., EEG channels).
    refdata : array, shape (dref, N)
        Reference signals (e.g., EOG channels).
    M : int
        Order (number of taps).
    eta : float
        Prior confidence factor for initial filter weight error (see paper / MATLAB code).
    eps : float
        Positive constant described in the reference (MATLAB default 1.5).
    lam : float
        Forgetting factor (MATLAB uses 'lambda').
    return_history : bool
        If True, returns Hh with shape (M*dref, deeg, N).
        Matches MATLAB behavior: stores H AFTER update at each i (as coded).
    verbose : bool
        Print progress.

    Returns
    -------
    Y : array, shape (deeg, N)
        Artifact-corrected output.
    H : array, shape (M*dref, deeg)
        Final filter weights.
    Hh : array, shape (M*dref, deeg, N)  (only if return_history=True)
        Weight evolution.
    """
    OVERFLOW = 1e12

    X = np.asarray(X, dtype=float)
    refdata = np.asarray(refdata, dtype=float)

    deeg, N = X.shape
    dref, Nref = refdata.shape
    if N != Nref:
        raise ValueError("Input X and refdata must have the same length (same N).")
    if M < 1 or M + 1 > N:
        # MATLAB initializes using samples 2..M+1, so we need at least M+1 samples
        raise ValueError("Need M >= 1 and N >= M+1 for this initialization.")

    p = M * dref  # regressor length

    # Initialize
    H = np.zeros((p, deeg), dtype=float)
    Y = np.zeros((deeg, N), dtype=float)

    # MATLAB init:
    # r = Xref(:,(M+1):-1:2); reshape(r', M*dref,1);
    # invP_hat = (1/eta)*I - eps^(-2)*r*r'
    r0_block = refdata[:, 1 : M + 1][:, ::-1]      # columns 2..M+1 in MATLAB (1-based)
    r0 = r0_block.T.reshape(p, 1)                  # (p,1)
    invP_hat = (1.0 / eta) * np.eye(p) - (eps ** -2) * (r0 @ r0.T)

    Hh = None
    if return_history:
        Hh = np.zeros((p, deeg, N), dtype=float)
        # MATLAB fills 1:M-1 with zeros(H); already zeros

    if verbose:
        print("(hinfew_regression) ", end="", flush=True)

    # MATLAB loop: for i = M:Leeg-1 (1-based)
    # Python: i = M-1 .. N-2 (0-based)
    for i in range(M - 1, N - 1):
        # r = Xref(:, i:-1:(i-M+1))
        r_block = refdata[:, i - M + 1 : i + 1][:, ::-1]
        r = r_block.T.reshape(p, 1)

        # r_next = Xref(:, i+1:-1:(i-M+2))
        r_next_block = refdata[:, i - M + 2 : i + 2][:, ::-1]
        r_next = r_next_block.T.reshape(p, 1)

        # invP_hat = lam*invP_hat + lam*r*r' - eps^(-2)*r_next*r_next'
        invP_hat = lam * invP_hat + lam * (r @ r.T) - (eps ** -2) * (r_next @ r_next.T)

        # P_hat = inv(invP_hat)
        # (use solve for stability)
        try:
            P_hat = np.linalg.inv(invP_hat)
        except np.linalg.LinAlgError as e:
            raise np.linalg.LinAlgError("invP_hat became singular/ill-conditioned.") from e

        # g = (P_hat*r) / (1 + r'*P_hat*r)
        Pr = P_hat @ r
        denom = 1.0 + float(r.T @ Pr)
        g = Pr / denom  # (p,1)

        # update = r'*H
        update = (r.T @ H).reshape(-1)  # (deeg,)
        if np.any(np.abs(update) > OVERFLOW):
            raise FloatingPointError("Algorithm became unstable (overflow).")

        # Y(:,i) = X(:,i) - update
        Y[:, i] = X[:, i] - update

        # e0 = X(:,i)' - r'*H  (same as above, kept to match MATLAB structure)
        e0 = (X[:, i] - update)  # (deeg,)

        # H = H + g*e0
        H = H + g @ e0.reshape(1, -1)

        # MATLAB stores Hh AFTER update: Hh(:,:,i) = H
        if return_history:
            Hh[:, :, i] = H

        if verbose and N >= 10 and (i + 1) % max(1, (N // 10)) == 0:
            print(".", end="", flush=True)

    if verbose:
        print("[OK]")

    return (Y, H, Hh) if return_history else (Y, H)
