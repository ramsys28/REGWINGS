import numpy as np

def hinftv_regression(
    X,
    refdata,
    M=3,
    eta=5e-3,
    rho=1e-5,
    eps=1.5,
    return_history=False,
    verbose=False,
):
    """
    H-infinity norm time-varying (TV) adaptive regression (MATLAB hinftv_regression port).

    Parameters
    ----------
    X : array, shape (deeg, N)
        Input data (e.g., EEG channels).
    refdata : array, shape (dref, N)
        Reference signals (e.g., EOG channels).
    M : int
        Order (number of taps).
    eta : float
        Prior factor for initial P (Pi0 = eta * I).
    rho : float
        Time-variation factor (Upsilon0 = rho * I), added each step.
    eps : float
        Positive constant described in the reference (MATLAB default 1.5).
    return_history : bool
        If True, returns Hh with shape (M*dref, deeg, N).
        Matches MATLAB behavior: stores H AFTER update at each i.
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
    if M < 1 or M > N:
        raise ValueError("M must be in [1, N].")

    p = M * dref  # regressor length

    # Initialization (MATLAB)
    H = np.zeros((p, deeg), dtype=float)
    Y = np.zeros((deeg, N), dtype=float)

    Upsilon0 = rho * np.eye(p)        # rho * I
    P = eta * np.eye(p)               # Pi0

    Hh = None
    if return_history:
        Hh = np.zeros((p, deeg, N), dtype=float)
        # MATLAB fills 1:M-1 with zeros(H); already zeros

    if verbose:
        print("(hinftv_regression) ", end="", flush=True)

    # MATLAB loop: for i = M:Leeg  (1-based)
    # Python: i = M-1 .. N-1 (0-based)
    for i in range(M - 1, N):
        # r = Xref(:, i:-1:(i-M+1)); reshape(r', M*dref, 1)
        r_block = refdata[:, i - M + 1 : i + 1][:, ::-1]  # (dref, M)
        r = r_block.T.reshape(p, 1)                       # (p, 1)

        # P_tilde = inv(inv(P) - eps^(-2) * r r')
        try:
            invP = np.linalg.inv(P)
        except np.linalg.LinAlgError as e:
            raise np.linalg.LinAlgError("P became singular/ill-conditioned.") from e

        invP_tilde_arg = invP - (eps ** -2) * (r @ r.T)
        try:
            P_tilde = np.linalg.inv(invP_tilde_arg)
        except np.linalg.LinAlgError as e:
            raise np.linalg.LinAlgError("inv(P) - eps^(-2) r r' became singular.") from e

        # g = (P_tilde r) / (1 + r' P_tilde r)
        Ptilde_r = P_tilde @ r
        denom = 1.0 + float(r.T @ Ptilde_r)
        g = Ptilde_r / denom  # (p, 1)

        # e0 = X(:,i)' - r' H   (vector over deeg channels)
        pred = (r.T @ H).reshape(-1)     # (deeg,)
        e0 = X[:, i] - pred              # (deeg,)

        # H = H + g e0
        H = H + g @ e0.reshape(1, -1)

        # store history AFTER update (matches MATLAB)
        if return_history:
            Hh[:, :, i] = H

        # P = inv(inv(P) + (1 - eps^(-2)) r r') + Upsilon0
        invP_next_arg = invP + (1.0 - (eps ** -2)) * (r @ r.T)
        try:
            P = np.linalg.inv(invP_next_arg) + Upsilon0
        except np.linalg.LinAlgError as e:
            raise np.linalg.LinAlgError("inv(P) + (1-eps^(-2)) r r' became singular.") from e

        # update = r' H, overflow check
        update = (r.T @ H).reshape(-1)
        if np.any(np.abs(update) > OVERFLOW):
            raise FloatingPointError("Algorithm became unstable (overflow).")

        # Y(:,i) = X(:,i) - update
        Y[:, i] = X[:, i] - update

        if verbose and N >= 10 and (i + 1) % max(1, (N // 10)) == 0:
            print(".", end="", flush=True)

    if verbose:
        print("[OK]")

    return (Y, H, Hh) if return_history else (Y, H)
