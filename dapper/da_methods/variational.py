"""Variational DA methods (iEnKS, 4D-Var, etc)."""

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

from . import da_method


@dataclass(kw_only=True)
class var_method:
    """Default variational arguments (shared via inheritance)."""

    Lag: int = 1
    nIter: int = 10
    wtol: float = 0


class iEnKS(da_method, var_method):
    """Iterative EnKS.

    Special cases: EnRML, ES-MDA, iEnKF, EnKF [raanes2019][].

    As in [bocquet2014][], optimization uses Gauss-Newton.
    See [bocquet2012a][] for Levenberg-Marquardt.
    If MDA=True, then there's not really any optimization,
    but rather Gaussian annealing.

    Args:
      upd_a (str):
        Analysis update form (flavour). One of:

        - "Sqrt"   : as in ETKF  , using a deterministic matrix square root transform.
        - "PertObs": as in EnRML , using stochastic, perturbed-observations.
        - "Order1" : as in DEnKF of [sakov2008b][].

      Lag:
        Length of the DA window (DAW, multiples of dko, i.e. cycles).

        - Lag=1 (default) => iterative "filter" iEnKF [sakov2012a][].
        - Lag=0           => maximum-likelihood filter [zupanski2005][].

      Shift : How far (in cycles) to slide the DAW.
              Fixed at 1 for code simplicity.

      nIter : Maximal num. of iterations used (>=1). Default: 10.
              Supporting nIter==0 requires more code than it's worth.

      wtol  : Rel. tolerance defining convergence.
              Default: 0 => always do nIter iterations.
              Recommended: 1e-5.

      MDA   : Use iterations of the "multiple data assimlation" type.
              Ref [emerick2012][]

      bundle: Use finite-diff. linearization instead of of least-squares regression.
              Makes the iEnKS very much alike the iterative, extended KF (IEKS).

      xN    : If set, use EnKF_N() pre-inflation. See further documentation there.

    Total number of model simulations (of duration dto): N * (nIter*Lag + 1).
    (due to boundary cases: only asymptotically valid)

    Refs: [bocquet2012a][], [bocquet2013][],
    [bocquet2014][].
    """

    upd_a: str
    N: int
    MDA: bool = False
    step: bool = False
    bundle: bool = False
    xN: float | None = None
    infl: float = 1.0
    rot: bool = False

    # NB It's very difficult to preview what should happen to
    # all of the time indices in all cases of nIter and Lag.
    # => Any changes to this function must be unit-tested via
    # scripts/test_iEnKS.py.

    # TODO 6:
    # - step length
    # - Implement quasi-static assimilation. Boc notes:
    #   * The 'balancing step' is complicated.
    #   * Trouble playing nice with '-N' inflation estimation.

    def assimilate(self, HMM, xx, yy):
        Ko = HMM.tseq.Ko

        assert HMM.Dyn.noise.C == 0, (
            "Q>0 not yet supported. See Sakov et al 2017: 'An iEnKF with mod. error'"
        )

        if self.bundle:
            EPS = 1e-4  # Sakov/Boc use T=EPS*eye(N), with EPS=1e-4, but I ...
        else:
            EPS = 1.0  # ... prefer using  T=EPS*T, yielding a conditional cloud shape

        # Initial ensemble
        E = HMM.X0.sample(self.N)

        # Forward ensemble to ko = 0 if Lag = 0
        t = 0
        k = 0
        if self.Lag == 0:
            for k, t, dt in HMM.tseq.cycle(ko=0):
                self.stats.assess(k - 1, None, "i", E=E)
                E = HMM.Dyn(E, t - dt, dt)

        # Loop over DA windows (DAW).
        for ko in progbar(range(0, Ko + self.Lag + 1)):
            kLag = ko - self.Lag
            DAW = range(max(0, kLag + 1), min(ko, Ko) + 1)
            Obs = HMM.Obs(ko)
            Rm12 = Obs.noise.C.sym_sqrt_inv

            # Assimilation (if ∃ "not-fully-assimlated" Obs).
            if ko <= Ko:
                E = iEnKS_update(
                    self.upd_a,
                    E,
                    DAW,
                    HMM,
                    self.stats,
                    EPS,
                    yy[ko],
                    (k, ko, t),
                    Rm12,
                    self.xN,
                    self.MDA,
                    (self.nIter, self.wtol),
                )
                E = post_process(E, self.infl, self.rot)

            # Slide/shift DAW by propagating smoothed ('s') ensemble from [kLag].
            if kLag >= 0:
                self.stats.assess(HMM.tseq.kko[kLag], kLag, "s", E=E)
            cycle_window = range(max(kLag + 1, 0), min(max(kLag + 1 + 1, 0), Ko + 1))

            for kCycle in cycle_window:
                for k, t, dt in HMM.tseq.cycle(kCycle):
                    self.stats.assess(k - 1, None, "i", E=E)
                    E = HMM.Dyn(E, t - dt, dt)

        self.stats.assess(k, Ko, "is", E=E)


def iEnKS_update(upd_a, E, DAW, HMM, stats, EPS, y, time, Rm12, xN, MDA, threshold):
    """Perform the iEnKS update.

    This implementation includes several flavours and forms,
    specified by `upd_a` (See `iEnKS`)
    """
    # distribute variable
    k, ko, t = time
    nIter, wtol = threshold
    N, Nx = E.shape

    # Init iterations.
    N1 = N - 1
    X0, x0 = center(E)  # Decompose ensemble.
    w = np.zeros(N)  # Control vector for the mean state.
    T = np.eye(N)  # Anomalies transform matrix.
    Tinv = np.eye(N)
    # Explicit Tinv [instead of tinv(T)] allows for merging MDA code
    # with iEnKS/EnRML code, and flop savings in 'Sqrt' case.

    for iteration in np.arange(nIter):
        # Reconstruct smoothed ensemble.
        E = x0 + (w + EPS * T) @ X0
        # Forecast.
        for kCycle in DAW:
            for k, t, dt in HMM.tseq.cycle(kCycle):  # noqa
                E = HMM.Dyn(E, t - dt, dt)
        # Observe.
        Eo = HMM.Obs(ko)(E)

        # Undo the bundle scaling of ensemble.
        if EPS != 1.0:
            E = inflate_ens(E, 1 / EPS)
            Eo = inflate_ens(Eo, 1 / EPS)

        # Assess forecast stats; store {Xf, T_old} for analysis assessment.
        if iteration == 0:
            stats.assess(k, ko, "f", E=E)
            Xf, xf = center(E)
        T_old = T

        # Prepare analysis.
        Y, xo = center(Eo)  # Get obs {anomalies, mean}.
        dy = (y - xo) @ Rm12.T  # Transform obs space.
        Y = Y @ Rm12.T  # Transform obs space.
        Y0 = Tinv @ Y  # "De-condition" the obs anomalies.

        Y0_true, _ = center(HMM.Obs(ko)(x0+X0))
#        Y0 = Y0_true

        V, s, UT = svd0(Y0)  # Decompose Y0.


        # Set "cov normlzt fctr" za ("effective ensemble size")
        # => pre_infl^2 = (N-1)/za.
        if xN is None:
            za = N1
        else:
            za = zeta_a(*hyperprior_coeffs(s, N, xN), w)
        if MDA:
            # inflation (factor: nIter) of the ObsErrCov.
            za *= nIter

        # Post. cov (approx) of w,
        # estimated at current iteration, raised to power.
        def Cowp(expo):
            return (V * (pad0(s**2, N) + za) ** -expo) @ V.T

        Cow1 = Cowp(1.0)

        if MDA:  # View update as annealing (progressive assimilation).
            Cow1 = Cow1 @ T  # apply previous update
            dw = dy @ Y.T @ Cow1
            if "PertObs" in upd_a:  # == "ES-MDA". By Emerick/Reynolds
                D = mean0(rng.standard_normal(Y.shape)) * np.sqrt(nIter)
                T -= (Y + D) @ Y.T @ Cow1
            elif "Sqrt" in upd_a:  # == "ETKF-ish". By Raanes
                T = Cowp(0.5) * np.sqrt(za) @ T
            elif "Order1" in upd_a:  # == "DEnKF-ish". By Emerick
                T -= 0.5 * Y @ Y.T @ Cow1
            # Tinv = eye(N) [as initialized] coz MDA does not de-condition.

        else:  # View update as Gauss-Newton optimzt. of log-posterior.
            grad = Y0 @ dy - w * za  # Cost function gradient
            dw = grad @ Cow1  # Gauss-Newton step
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

        dy_tmp = (y - HMM.Obs(ko)(x0 + w @ X0)) @ Rm12.T
        dy_tmp_ap = w @ Y0 + dy
        dy_tmp_ap2 = w @ Y0_true + dy
        loss = 0.5 * ( w @ w + dy_tmp @ dy_tmp )
        loss_ap = 0.5 * ( w @ w + dy_tmp_ap @ dy_tmp_ap )
        loss_ap2 = 0.5 * ( w @ w + dy_tmp_ap2 @ dy_tmp_ap2 )
#        if ko == 100 :
#            print( "iter, loss, loss_ap bef", iteration, loss, loss_ap , loss_ap2 )
        w += dw
        dy_tmp = (y - HMM.Obs(ko)(x0 + w @ X0)) @ Rm12.T
        dy_tmp_ap = w @ Y0 + dy
        dy_tmp_ap2 = w @ Y0_true + dy
        loss = 0.5 * ( w @ w + dy_tmp @ dy_tmp )
        loss_ap = 0.5 * ( w @ w + dy_tmp_ap @ dy_tmp_ap )
        loss_ap2 = 0.5 * ( w @ w + dy_tmp_ap2 @ dy_tmp_ap2 )
#        if ko == 100 :
#            print( "iter, loss, loss_ap aft ", iteration, loss, loss_ap , loss_ap2 )

#        raise ValueError("Stop here")

        if dw @ dw < wtol * N:
#            if ko == 100 :
#                print("converged",iteration, dw@dw / (wtol*N), w@w / (wtol*N) )
            break
#        else:
#            if ko == 100 :
#                print("not converged",iteration, dw@dw / (wtol*N) , w@w / (wtol*N) )
#    if ko == 100 :
#        raise ValueError("Stop here")

    # Assess (analysis) stats.
    # The final_increment is a linearization to
    # (i) avoid re-running the model and
    # (ii) reproduce EnKF in case nIter==1.
    final_increment = (dw + T - T_old) @ Xf
    # See docs/images/snippets/iEnKS_Ea.jpg.
    stats.assess(k, ko, "a", E=E + final_increment)
    stats.iters.a[ko] = iteration + 1
    if xN:
        stats.infl.a[ko] = np.sqrt(N1 / za)

    # Final (smoothed) estimate of E at [kLag].
    E = x0 + (w + T) @ X0

    return E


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
                xc = HMM.Dyn(xc, t - dt, dt)
                if use_tlm: 
                    X1, _ = center(E)  
                    X1 = X1 @ HMM.Dyn.linear(xc, t - dt, dt) ### (N, Nx) @ (Nx, Nx)
                    E = xc + X1
                else: 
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



class Var4D(da_method, var_method):
    """4D-Var.

    *** Note ***
    X, Y in this code has the size (Nx, N) and (Ny, N), instead of (N, Nx) and (N, Ny) used in iEnKS
    note that this code does never use HMM.Dyn(X, t-dt, dt) and HMM.Obs(ko)(X) which is not valid
    also, svd0(Y.T) instead of svd0(Y0)
    ***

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

    def assimilate(self, HMM, xx, yy):
        Ko = HMM.tseq.Ko
        Nx = HMM.Dyn.M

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
                w = np.zeros(Nx)  # Control vector for the mean state.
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
                    V, s, UT = svd0(Y.T)  # Decomp for lin-alg update comps.

                    # Post. cov (approx) of w,
                    # estimated at current iteration, raised to power.
                    Cow1 = (V * (pad0(s**2, Nx) + 1) ** -1.0) @ V.T

                    # Compute analysis update.
                    grad = Y.T @ dy - w  # Cost function gradient
                    dw = Cow1 @ grad  # Gauss-Newton step
                    w += dw  # Step

                    if dw @ dw < self.wtol * Nx:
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


class Var4D_adj(da_method, var_method):
    B: Optional[np.ndarray] = None
    xB: float = 1.0

    eps: float = 1.0e-3

    def assimilate(self, HMM, xx, yy):
        Ko = HMM.tseq.Ko
        Nx = HMM.Dyn.M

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
                w = np.zeros(Nx)  # Control vector for the mean state.
                x0 = x.copy()  # Increment reference.

                for iteration in np.arange(self.nIter):
                    # Reconstruct smoothed state.
                    x = x0 + B12 @ w
                    X = B12  # Aggregate composite TLMs onto B12
                    # Forecast.
                    for kCycle in DAW:
                        for k, t, dt in HMM.tseq.cycle(kCycle):  # noqa
                            X = HMM.Dyn.linear(x, t - dt, dt) @ X
                            M = HMM.Dyn.linear(x, t - dt, dt)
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

#                    # Compute analysis update.
#                    grad = Y.T @ dy - w  # Cost function gradient

                    # normalized innovation in model space 
                    grad = Obs.linear(x).T @ Rm12 @ dy

                    # adjoint as T of TLM
                    grad = M.T @ grad
 
                    # coefficient in ensemble space 
                    grad = B12.T @ grad - w
                    dw = self.eps * grad  # Gauss-Newton step
                    print("grad adj",grad)                    
                    print("dw adj",dw)                    


                    #### only for diagnostics 
                    # Post. cov (approx) of w,
                    # estimated at current iteration, raised to power.
                    V, s, UT = svd0(Y.T)  # Decomp for lin-alg update comps.
                    Cow1 = (V * (pad0(s**2, Nx) + 1) ** -1.0) @ V.T

                    grad = Y.T @ dy - w  # Cost function gradient
                    dw = Cow1 @ grad  # Gauss-Newton step
                    print("grad orig",grad)                    
                    print("dw orig",dw)                    
                    raise StopIteration
 

                    w += dw  # Step



                    if dw @ dw < self.wtol * Nx:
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
