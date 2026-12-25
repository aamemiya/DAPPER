"""User-defined DA methods (iEnKS_ext, 4D-Var_reduce, 3D-Var_grad)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.linalg as sla

from dapper.da_methods.ensemble import hyperprior_coeffs, post_process, zeta_a
from dapper.stats import center, inflate_ens, mean0
from dapper.tools.linalg import pad0, svd0, tinv
from dapper.tools.matrices import CovMat
from dapper.tools.progressbar import progbar
from dapper.tools.seeding import rng

import dapper.tools.series as series
from dapper.da_methods.baseline import fit_sigmoid
from dapper.tools.linalg import mrdiv

from dapper.da_methods.variational import var_method
from . import da_method

class EKF(da_method):
    """Extended Kalman Filter.
    """

    B: Optional[np.ndarray] = None
    xB: float = 1.0
    Q: Optional[np.ndarray] = None
    xQ: float = 0.0

    def assimilate(self, HMM, xx, yy):
        Id = np.eye(HMM.Nx)

        ### B as initial P 
        if isinstance(self.B, np.ndarray):
            # compare ndarray 1st to avoid == error for ndarray
            B = self.B.astype(float)
        elif self.B in (None, "clim"):
            # Use climatological cov, estimated from truth
            B = np.cov(xx.T)
        elif self.B == "eye":
            B = Id
        else:
            raise ValueError("Bad input B.")
        B *= self.xB

        ### System noise Q 
        if isinstance(self.Q, np.ndarray):
            # compare ndarray 1st to avoid == error for ndarray
            Q = self.Q.astype(float)
        elif self.Q == "clim":
            # Use climatological cov, estimated from truth
            Q = np.cov(xx.T)
        elif self.Q in (None, "eye"):
            Q = Id
        else:
            raise ValueError("Bad input Q.")
        Q *= self.xQ


        # ONLY USED FOR DIAGNOSTICS, not to change the Kalman gain.
        CC = 2 * np.cov(xx.T)
        L = series.estimate_corr_length(center(xx)[0].ravel(order="F"))
        P = HMM.X0.C.full
        SM = fit_sigmoid(P.trace() / CC.trace(), L, 0)

        # Init
        mu = HMM.X0.mu
        P = B

        self.stats.assess(0, mu=mu, Cov=P)

        for k, ko, t, dt in progbar(HMM.tseq.ticker):
            # Forecast
            mu = HMM.Dyn(mu, t - dt, dt)
            M = HMM.Dyn.linear(mu, t - dt, dt)
            # P_f
            P = M.T @ P @ M + Q

            if ko is not None:
                self.stats.assess(k, ko, "f", mu=mu, Cov=P)

                # Analysis
                H = HMM.Obs(ko).linear(mu)
                KG = mrdiv(P @ H.T, H @ P @ H.T + HMM.Obs(ko).noise.C.full)
                mu = mu + KG @ (yy[ko] - HMM.Obs(ko)(mu))

                # P_a
                P = (Id - KG @ H) @ P

            self.stats.assess(k, ko, mu=mu, Cov=P)


class iEnKS_ext(da_method, var_method):
    """Iterative EnKS extended
    - option to use a separate "control" member for first guess

    """

    upd_a: str
    N: int
    step: bool = False
    infl: float = 1.0
    rot: bool = False

    use_ctl: bool = False ### control member
    use_tlm: bool = False ### set use_tlm=True and use_ctl=True for hybrid 4DVar
    Nc: int = 0 ### number of basis vectors for climatological B12
    xB: float = 1.0 
    
    ko_monit = 100

    def assimilate(self, HMM, xx, yy):
        Ko = HMM.tseq.Ko

        assert HMM.Dyn.noise.C == 0, (
            "Q>0 not yet supported. See Sakov et al 2017: 'An iEnKF with mod. error'"
        )
        # Initial ensemble
        E = HMM.X0.sample(self.N)

        if self.use_ctl: 
            # Initial control
            xc = HMM.X0.sample(1)

        if self.Nc > 0 :
            B = np.cov(xx.T)
            B *= self.xB
            eigen = CovMat(B).ews
            vec = CovMat(B).V
            Ie = np.diag(eigen)
            Ies = np.diag(np.sqrt(eigen))
            Bc12 = Ies[:self.Nc,:self.Nc] @ vec[:,:self.Nc].T
        else:
            Bc12 = None
 

        # Forward ensemble to ko = 0 if Lag = 0
        t = 0
        k = 0
        if self.Lag == 0:
            for k, t, dt in HMM.tseq.cycle(ko=0):
                self.stats.assess(k - 1, None, "i", E=E)
                E = HMM.Dyn(E, t - dt, dt)
                if self.use_ctl:
                    xc = HMM.Dyn(xc, t - dt, dt)
        
        # recentering
        if self.use_ctl: 
            X0, x0 = center(E)
            E = xc + X0

        # Loop over DA windows (DAW).
        for ko in progbar(range(0, Ko + self.Lag + 1)):
            kLag = ko - self.Lag
            DAW = range(max(0, kLag + 1), min(ko, Ko) + 1)
            Obs = HMM.Obs(ko)
            Rm12 = Obs.noise.C.sym_sqrt_inv

            # Assimilation (if ∃ "not-fully-assimlated" Obs).
            if ko <= Ko:

                if ko == self.ko_monit : 

                    self.use_tlm = True

                    E = iEnKS_ext_update_monit(
                        self.upd_a,
                        E,
                        Bc12,
                        DAW,
                        HMM,
                        self.stats,
                        yy[ko],
                        (k, ko, t),
                        Rm12,
                        (self.nIter, self.wtol),
                        self.use_ctl,
                        self.use_tlm,
                    )

                    raise ValueError("Stop here.")


                E = iEnKS_ext_update(
                    self.upd_a,
                    E,
                    Bc12,
                    DAW,
                    HMM,
                    self.stats,
                    yy[ko],
                    (k, ko, t),
                    Rm12,
                    (self.nIter, self.wtol),
                    self.use_ctl,
                    self.use_tlm,
                )
                E = post_process(E, self.infl, self.rot)

            # get control analysis
            if self.use_ctl: 
                _, xc = center(E)

            # Slide/shift DAW by propagating smoothed ('s') ensemble from [kLag].
            if kLag >= 0:
                self.stats.assess(HMM.tseq.kko[kLag], kLag, "s", E=E)
            cycle_window = range(max(kLag + 1, 0), min(max(kLag + 1 + 1, 0), Ko + 1))

            for kCycle in cycle_window:
                for k, t, dt in HMM.tseq.cycle(kCycle):
                    self.stats.assess(k - 1, None, "i", E=E)
                    E = HMM.Dyn(E, t - dt, dt)
                    if self.use_ctl: 
                        xc = HMM.Dyn(xc, t - dt, dt)
            if self.use_ctl: 
               X0, x0 = center(E)
               E = xc + X0

        self.stats.assess(k, Ko, "is", E=E)

def iEnKS_ext_update(upd_a, E, Bc12, DAW, HMM, stats, y, time, Rm12, threshold, use_ctl, use_tlm):
    """Perform the iEnKS update.

    This implementation includes several flavours and forms,
    specified by `upd_a` (See `iEnKS`)
    """
    # distribute variable
    k, ko, t = time
    nIter, wtol = threshold
    N, Nx = E.shape
    if Bc12 is not None:
        Nc, Ncx = Bc12.shape
        assert Ncx == Nx, "Ncx and Nx does not match"
    else:
        Nc = 0
    # Init iterations.
    N1 = N - 1
    N_ext = N + Nc
    N1_ext = N_ext - 1
    X0, x0 = center(E)  # Decompose ensemble.
    w = np.zeros(N)  # Control vector for the mean state.
    wc = np.zeros(Nc)  # Control vector for the mean state.
    w_ext = np.zeros(N_ext)  # Control vector for the mean state.
    T = np.eye(N)  # Anomalies transform matrix.
    Tinv = np.eye(N)
    # Explicit Tinv [instead of tinv(T)] allows for merging MDA code
    # with iEnKS/EnRML code, and flop savings in 'Sqrt' case.

    for iteration in np.arange(nIter):
        # Reconstruct smoothed ensemble.
        xc = x0 + w @ X0
        if Bc12 is not None:
            xc += wc @ Bc12
        E = xc + T @ X0
        # Forecast.
        for kCycle in DAW:
            for k, t, dt in HMM.tseq.cycle(kCycle):  # noqa
                if use_tlm: 
                    xc = HMM.Dyn(xc, t - dt, dt)
                    X1, _ = center(E)  
                    X1 = X1 @ HMM.Dyn.linear(xc, t - dt, dt) ### (N, Nx) @ (Nx, Nx)
                    E = xc + X1
                else: 
                    xc = HMM.Dyn(xc, t - dt, dt)
                    E = HMM.Dyn(E, t - dt, dt)

        # Assess forecast stats; store {Xf, T_old} for analysis assessment.
        if iteration == 0:
            stats.assess(k, ko, "f", E=E)
            Xf, xf = center(E)
        T_old = T

        if use_tlm:
            xo = HMM.Obs(ko)(xc)
            Y = X1 @ HMM.Obs(ko).linear(xc).T ### (N, Nx) @ (Nx, Ny)
        else: 
        # Observe.
            Eo = HMM.Obs(ko)(E)
        # Prepare analysis.
            Y, xo = center(Eo)  # Get obs {anomalies, mean}.
            if use_ctl:
                xo = HMM.Obs(ko)(xc)

        dy = (y - xo) @ Rm12.T  # Transform obs space.
        Y = Y @ Rm12.T  # Transform obs space.
        Y0 = Tinv @ Y  # "De-condition" the obs anomalies.

        if Bc12 is not None: 
            Yc =  Bc12 @ HMM.Obs(ko).linear(xo).T ### (N, Nx) @ (Nx, Ny)
            Yc = Yc @ Rm12.T  # Transform obs space.
            Y_ext = np.concatenate((Y0,Yc),axis=0) ### extended ensemble
        else:
            Y_ext = Y0

        V, s, UT = svd0(Y0)  # Decompose Y0.
        V_ext, s_ext, UT_ext = svd0(Y_ext)  # Decompose (Y0 Yc).

        # Post. cov (approx) of w,
        # estimated at current iteration, raised to power.
        def Cowp(expo):
            return (V * (pad0(s**2, N) + N1) ** -expo) @ V.T
        def Cowp_ext(expo):
            return (V_ext * (pad0(s_ext**2, N_ext) + N1_ext) ** -expo) @ V_ext.T


        Cow1 = Cowp(1.0)
        Cow1_ext = Cowp_ext(1.0)

        grad = Y_ext @ dy - w_ext * N1_ext # Cost function gradient
        dw_ext = grad @ Cow1_ext  # Gauss-Newton step
        # ETKF-ish". By Bocquet/Sakov.
        if "Sqrt" in upd_a:
            # Sqrt-transforms
            T = Cowp(0.5) * np.sqrt(N1)
            Tinv = Cowp(-0.5) / np.sqrt(N1)
            # Tinv saves time [vs tinv(T)] when Nx<N
        # "EnRML". By Oliver/Chen/Raanes/Evensen/Stordal.
        elif "PertObs" in upd_a:
            D = mean0(rng.standard_normal(Y.shape)) if iteration == 0 else D
            gradT = -(Y + D) @ Y0.T + N1 * (np.eye(N) - T)
            T = T + gradT @ Cow1
            # Tinv= tinv(T, threshold=N1)  # unstable
            Tinv = sla.inv(T + 1)  # the +1 is for stability.
        # "DEnKF-ish". By Raanes.
        elif "Order1" in upd_a:
            # Included for completeness; does not make much sense.
            gradT = -0.5 * Y @ Y0.T + N1 * (np.eye(N) - T)
            T = T + gradT @ Cow1
            Tinv = tinv(T, threshold=N1)
        w_ext += dw_ext
        w = w_ext[:N]
        wc = w_ext[N:]
        if dw_ext @ dw_ext < wtol * N_ext:
            break

    # Assess (analysis) stats.
    # The final_increment is a linearization to
    # (i) avoid re-running the model and
    # (ii) reproduce EnKF in case nIter==1.
    final_increment = (dw_ext[:N] + T - T_old) @ Xf
    # See docs/images/snippets/iEnKS_Ea.jpg.
    stats.assess(k, ko, "a", E=E + final_increment)
    stats.iters.a[ko] = iteration + 1

    # Final (smoothed) estimate of E at [kLag].
    E = x0 + (w + T) @ X0
    if Bc12 is not None: 
        E += wc @ Bc12

    return E


def iEnKS_ext_update_monit(upd_a, E, Bc12, DAW, HMM, stats, y, time, Rm12, threshold, use_ctl, use_tlm):
    """Perform the iEnKS update.

    This implementation includes several flavours and forms,
    specified by `upd_a` (See `iEnKS`)
    """
    # distribute variable
    k, ko, t = time
    nIter, wtol = threshold
    N, Nx = E.shape
    if Bc12 is not None:
        Nc, Ncx = Bc12.shape
        assert Ncx == Nx, "Ncx and Nx does not match"
    else:
        Nc = 0
    # Init iterations.
    N1 = N - 1
    N_ext = N + Nc
    N1_ext = N_ext - 1
    X0, x0 = center(E)  # Decompose ensemble.
    w = np.zeros(N)  # Control vector for the mean state.
    wc = np.zeros(Nc)  # Control vector for the mean state.
    w_ext = np.zeros(N_ext)  # Control vector for the mean state.
    T = np.eye(N)  # Anomalies transform matrix.
    Tinv = np.eye(N)
    # Explicit Tinv [instead of tinv(T)] allows for merging MDA code
    # with iEnKS/EnRML code, and flop savings in 'Sqrt' case.

    for iteration in np.arange(nIter):
        # Reconstruct smoothed ensemble.
        xc = x0 + w @ X0
        if Bc12 is not None:
            xc += wc @ Bc12
        E = xc + T @ X0
        X1, _ = center(E)

        print("iter",iteration)
        print("w")
        print(w)
        print("xc, E0, X0 t=0")
        print(xc)
        print(E[0,:])
        print(X1[0,:])

        # Forecast.
        for kCycle in DAW:
            for k, t, dt in HMM.tseq.cycle(kCycle):  # noqa
                print("kCycle, k, t ,dt",kCycle, k, t, dt)
                if use_tlm: 
                    X1, _ = center(E)  
                    X1 = X1 @ HMM.Dyn.linear(xc, t - dt, dt) ### (N, Nx) @ (Nx, Nx)
                    xc = HMM.Dyn(xc, t - dt, dt)
                    E = xc + X1
                else: 
                    xc = HMM.Dyn(xc, t - dt, dt)
                    E = HMM.Dyn(E, t - dt, dt)
                    X1, _ = center(E)
                print("xc, E1, X1 t=1")
                print(xc)
                print(E[0,:])
                print(X1[0,:])

        # Assess forecast stats; store {Xf, T_old} for analysis assessment.
        if iteration == 0:
            stats.assess(k, ko, "f", E=E)
            Xf, xf = center(E)
        T_old = T

        if use_tlm:
            xo = HMM.Obs(ko)(xc)
            Y = X1 @ HMM.Obs(ko).linear(xc).T ### (N, Nx) @ (Nx, Ny)
        else: 
        # Observe.
            Eo = HMM.Obs(ko)(E)
        # Prepare analysis.
            Y, xo = center(Eo)  # Get obs {anomalies, mean}.
            if use_ctl:
                xo = HMM.Obs(ko)(xc)

        dy = (y - xo) @ Rm12.T  # Transform obs space.
        Y = Y @ Rm12.T  # Transform obs space.
        Y0 = Tinv @ Y  # "De-condition" the obs anomalies.

        if Bc12 is not None: 
            Yc =  Bc12 @ HMM.Obs(ko).linear(xo).T ### (N, Nx) @ (Nx, Ny)
            Yc = Yc @ Rm12.T  # Transform obs space.
            Y_ext = np.concatenate((Y0,Yc),axis=0) ### extended ensemble
        else:
            Y_ext = Y0

        V, s, UT = svd0(Y0)  # Decompose Y0.
        V_ext, s_ext, UT_ext = svd0(Y_ext)  # Decompose (Y0 Yc).

        # Post. cov (approx) of w,
        # estimated at current iteration, raised to power.
        def Cowp(expo):
            return (V * (pad0(s**2, N) + N1) ** -expo) @ V.T
        def Cowp_ext(expo):
            return (V_ext * (pad0(s_ext**2, N_ext) + N1_ext) ** -expo) @ V_ext.T


        Cow1 = Cowp(1.0)
        Cow1_ext = Cowp_ext(1.0)

        grad = Y_ext @ dy - w_ext * N1_ext # Cost function gradient
        dw_ext = grad @ Cow1_ext  # Gauss-Newton step
        # ETKF-ish". By Bocquet/Sakov.
        if "Sqrt" in upd_a:
            # Sqrt-transforms
            T = Cowp(0.5) * np.sqrt(N1)
            Tinv = Cowp(-0.5) / np.sqrt(N1)
            # Tinv saves time [vs tinv(T)] when Nx<N
        # "EnRML". By Oliver/Chen/Raanes/Evensen/Stordal.
        elif "PertObs" in upd_a:
            D = mean0(rng.standard_normal(Y.shape)) if iteration == 0 else D
            gradT = -(Y + D) @ Y0.T + N1 * (np.eye(N) - T)
            T = T + gradT @ Cow1
            # Tinv= tinv(T, threshold=N1)  # unstable
            Tinv = sla.inv(T + 1)  # the +1 is for stability.
        # "DEnKF-ish". By Raanes.
        elif "Order1" in upd_a:
            # Included for completeness; does not make much sense.
            gradT = -0.5 * Y @ Y0.T + N1 * (np.eye(N) - T)
            T = T + gradT @ Cow1
            Tinv = tinv(T, threshold=N1)
        w_ext += dw_ext
        w = w_ext[:N]
        wc = w_ext[N:]
        if dw_ext @ dw_ext < wtol * N_ext:
            break

    # Assess (analysis) stats.
    # The final_increment is a linearization to
    # (i) avoid re-running the model and
    # (ii) reproduce EnKF in case nIter==1.
    final_increment = (dw_ext[:N] + T - T_old) @ Xf
    # See docs/images/snippets/iEnKS_Ea.jpg.
    stats.assess(k, ko, "a", E=E + final_increment)
    stats.iters.a[ko] = iteration + 1

    # Final (smoothed) estimate of E at [kLag].
    E = x0 + (w + T) @ X0
    if Bc12 is not None: 
        E += wc @ Bc12

    return E

class Var4D_reduce(da_method, var_method):
    """4D-Var.

    Cycling scheme is same as in iEnKS (i.e. the shift is always 1*ko).

    This implementation does NOT do gradient decent (nor quasi-Newton)
    in an inner loop, with simplified models.
    Instead, each (outer) iteration is computed
    non-iteratively as a Gauss-Newton step.
    Thus, since the full (approximate) Hessian is formed,
    there is no benefit to the adjoint trick (back-propagation).
    => This implementation is not suited for big systems.

    Incremental formulation is used, so the formulae look like the ones in iEnKS.
    """

    B: Optional[np.ndarray] = None
    xB: float = 1.0
    Neff: int = 0 

    def assimilate(self, HMM, xx, yy):
        Ko = HMM.tseq.Ko
        Nx = HMM.Dyn.M

        if self.Neff == 0: 
            Neff = Nx
        else: 
            Neff = self.Neff
            if not self.B in (None, "clim"):
                raise ValueError("Neff is only for Bclim")
        # Set background covariance. Note that it is static (compare to iEnKS).
        if isinstance(self.B, np.ndarray):
            # compare ndarray 1st to avoid == error for ndarray
            B = self.B.astype(float)
        elif self.B in (None, "clim"):
            # Use climatological cov, estimated from truth
            B = np.cov(xx.T)
        elif self.B == "eye":
            B = np.eye(Nx)
        else:
            raise ValueError("Bad input B.")
        B *= self.xB
        B12 = CovMat(B).sym_sqrt

        eigen = CovMat(B).ews
        vec = CovMat(B).V
        Ie = np.diag(eigen)
        Ies = np.diag(np.sqrt(eigen))
        B12 = vec[:,:Neff] @ Ies[:Neff,:Neff]

        B = vec[:,:Neff] @ Ie[:Neff,:Neff] @ vec[:,:Neff].T 

        # Init
        x = HMM.X0.mu
        self.stats.assess(0, mu=x, Cov=B)

        # Loop over DA windows (DAW).
        for ko in progbar(np.arange(-1, Ko + self.Lag + 1)):
            kLag = ko - self.Lag
            DAW = range(max(0, kLag + 1), min(ko, Ko) + 1)

            # Assimilation (if ∃ "not-fully-assimlated" Obs).
            if 0 <= ko <= Ko:
                # Init iterations.
                #w = np.zeros(Nx)  # Control vector for the mean state.
                w = np.zeros(Neff)  # Control vector for the mean state.
                x0 = x.copy()  # Increment reference.

                for iteration in np.arange(self.nIter):
                    # Reconstruct smoothed state.
                    x = x0 + B12 @ w
                    X = B12  # Aggregate composite TLMs onto B12
                    # Forecast.
                    for kCycle in DAW:
                        for k, t, dt in HMM.tseq.cycle(kCycle):  # noqa
                            X = HMM.Dyn.linear(x, t - dt, dt) @ X
                            x = HMM.Dyn(x, t - dt, dt)

                    # Assess forecast self.stats
                    if iteration == 0:
                        self.stats.assess(k, ko, "f", mu=x, Cov=X @ X.T)

                    # Observe.
                    Obs = HMM.Obs(ko)
                    Rm12 = Obs.noise.C.sym_sqrt_inv
                    Y = Obs.linear(x) @ X
                    xo = Obs(x)

                    # Analysis prep.
                    y = yy[ko]  # Get current obs
                    dy = Rm12 @ (y - xo)  # Transform obs space.
                    Y = Rm12 @ Y  # Transform obs space.



                    ### rewrite this for reduced-order Y

                    V, s, UT = svd0(Y.T)  # Decomp for lin-alg update comps.



                    # Post. cov (approx) of w,
                    # estimated at current iteration, raised to power.
                    Cow1 = (V * (pad0(s**2, Neff) + 1) ** -1.0) @ V.T

                    # Compute analysis update.
                    grad = Y.T @ dy - w  # Cost function gradient
                    dw = Cow1 @ grad  # Gauss-Newton step
                    w += dw  # Step

                    if dw @ dw < self.wtol * Neff:
                        break

                # Assess (analysis) self.stats.
                final_increment = X @ dw
                self.stats.assess(
                    k, ko, "a", mu=x + final_increment, Cov=X @ Cow1 @ X.T
                )
                self.stats.iters.a[ko] = iteration + 1

                # Final (smoothed) estimate at [kLag].
                x = x0 + B12 @ w
                X = B12

            # Slide/shift DAW by propagating smoothed ('s') state from [kLag].
            if -1 <= kLag < Ko:
                if kLag >= 0:
                    self.stats.assess(
                        HMM.tseq.kko[kLag], kLag, "s", mu=x, Cov=X @ Cow1 @ X.T
                    )
                for k, t, dt in HMM.tseq.cycle(kLag + 1):
#                    self.stats.assess(k - 1, None, "i", mu=x, Cov=Y @ Y.T)
                    self.stats.assess(k - 1, None, "i", mu=x, Cov=X @ Cow1 @ X.T)
                    X = HMM.Dyn.linear(x, t - dt, dt) @ X
                    x = HMM.Dyn(x, t - dt, dt)

        self.stats.assess(k, Ko, "is", mu=x, Cov=X @ Cow1 @ X.T)


class Var3D_grad(da_method, var_method):
    """3D-Var -- a baseline/reference method.

    This implementation is not "Var"-ish: there is no *iterative* optimzt.
    Instead, it does the full analysis update in one step: the Kalman filter,
    with the background covariance being user specified, through B and xB.
    """

    B: Optional[np.ndarray] = None
    xB: float = 1.0
    Lag: int = 0
 
    def assimilate(self, HMM, xx, yy):
        Ko = HMM.tseq.Ko
        Nx = HMM.Dyn.M

        Id = np.eye(HMM.Nx)
        if isinstance(self.B, np.ndarray):
            # compare ndarray 1st to avoid == error for ndarray
            B = self.B.astype(float)
        elif self.B in (None, "clim"):
            # Use climatological cov, estimated from truth
            B = np.cov(xx.T)
        elif self.B == "eye":
            B = Id
        else:
            raise ValueError("Bad input B.")
        B *= self.xB

        # ONLY USED FOR DIAGNOSTICS, not to change the Kalman gain.
        CC = 2 * np.cov(xx.T)
        L = series.estimate_corr_length(center(xx)[0].ravel(order="F"))
        P = HMM.X0.C.full
        SM = fit_sigmoid(P.trace() / CC.trace(), L, 0)

        # Init
        mu = HMM.X0.mu
        self.stats.assess(0, mu=mu, Cov=P)

        Bm = tinv(B) ### simplest direct inverse

        for k, ko, t, dt in progbar(HMM.tseq.ticker):
            # Forecast
            mu = HMM.Dyn(mu, t - dt, dt)
            P = CC * SM(k)

            if 0 <= ko <= Ko:
                # Init iterations.
                w = np.zeros(Nx)  # Control vector for the mean state.

                # Assess forecast self.stats
                self.stats.assess(k, ko, "f", mu=mu, Cov=P)

                for iteration in np.arange(self.nIter):
                    # Observe.
                    Obs = HMM.Obs(ko)
                    Rm = Obs.noise.C.inv
                    xo = Obs(mu+w)
                    H = Obs.linear(mu)

                    # Analysis prep.
                    y = yy[ko]  # Get current obs

                    ### 
                    KG = mrdiv(B @ H.T, H @ B @ H.T + HMM.Obs(ko).noise.C.full)
                    w_true = KG @ (y - xo)

                    # Post. cov (approx) of w,
                    # estimated at current iteration, raised to power.
                    Cow1 = tinv(Bm + H.T @ Rm @ H)
 
                    # Compute analysis update.
                    cost_old = 0.5 * (w @ Bm @ w + (y - xo) @ Rm @ (y - xo)) # Cost function
                    grad = Bm @ w - H.T @ Rm @ (y - xo) # Cost function gradient
                    dw = - Cow1 @ grad  # Gauss-Newton step
                    w_old = w  # Step
                    w += dw  # Step
                    w_new = w  # Step
                    xo = mu + w
                    cost_new = 0.5 * (w @ Bm @ w + (y - xo) @ Rm @ (y - xo)) # Cost function
                    xo = mu + w_true
                    cost_true = 0.5 * (w_true @ Bm @ w_true + (y - xo) @ Rm @ (y - xo)) # Cost function
#                    print("Cow1",Cow1)
#                    print("grad",grad)
#                    print("w_true",w_true)
#                    print("cost_true",cost_true)
#                    print("w_old",w_old)
#                    print("cost_old",cost_old)
#                    print("w_new",w_new)
#                    print("cost_new",cost_new)
#                    raise StopIteration
        #             quit()

                    if dw @ dw < self.wtol * Nx:
                        break

                # Analysis
                mu = mu + w

                # Re-calibrate fit_sigmoid with new W0 = Pa/B
                P = Cow1
                SM = fit_sigmoid(P.trace() / CC.trace(), L, k)

            self.stats.assess(k, ko, mu=mu, Cov=P)
