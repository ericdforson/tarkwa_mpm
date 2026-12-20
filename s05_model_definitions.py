"""Section 5. Model definitions

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

class OCSVM:
    way, uses_labels = "1. One-class", True
    def __init__(self, nu=0.2, gamma_mult=1.0):
        self.nu, self.gamma_mult = nu, gamma_mult
    def fit(self, Xp, Xbg, ctx=None):
        self.pca = PCA(n_components=OCSVM_PCA_VAR, random_state=RANDOM_STATE).fit(Xbg) if OCSVM_PCA_VAR else None
        Z = self.pca.transform(Xp) if self.pca else Xp
        self.m = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma_mult / Z.shape[1]).fit(Z)
        return self
    def score(self, X):
        return self.m.decision_function(self.pca.transform(X) if self.pca else X)

class GMMDensity:
    way, uses_labels = "1. One-class", True
    def fit(self, Xp, Xbg, ctx=None):
        best = None
        for k in range(1, min(GMM_MAX_COMPONENTS, max(1, len(Xp) // 15)) + 1):
            g = GaussianMixture(k, covariance_type="diag", reg_covar=1e-2, n_init=3,
                                random_state=RANDOM_STATE).fit(Xp)
            if best is None or g.bic(Xp) < best.bic(Xp):
                best = g
        self.m = best
        return self
    def score(self, X):
        return self.m.score_samples(X)

class BaggingPU:
    """Mordelet and Vert style bagging. Each bag trains a tree on all positives versus an equal-sized
    random draw of unlabeled cells. The score is the mean positive-class probability over bags."""
    way, uses_labels = "2. PU learning", True
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        self.trees = []
        for t in range(PU_BAGS):
            u = Xbg[r.choice(len(Xbg), size=len(Xp), replace=True)]
            p = Xp[r.choice(len(Xp), size=len(Xp), replace=True)]
            tree = DecisionTreeClassifier(max_features="sqrt", min_samples_leaf=2,
                                          random_state=int(r.integers(1e9)))
            self.trees.append(tree.fit(np.r_[p, u], np.r_[np.ones(len(p)), np.zeros(len(u))]))
        return self
    def score(self, X):
        return np.mean([t.predict_proba(X)[:, 1] for t in self.trees], axis=0)

class ElkanNotoRF:
    """Elkan and Noto (2008). g(x)=P(labelled|x) from a random forest of positives versus unlabeled cells,
    Platt-calibrated on out-of-bag scores. c = mean g over positives (out-of-bag). P(y=1|x) = g(x)/c."""
    way, uses_labels = "2. PU learning", True
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        U = Xbg[r.choice(len(Xbg), size=min(EN_UNLABELED, len(Xbg)), replace=False)]
        X = np.r_[Xp, U]; s = np.r_[np.ones(len(Xp)), np.zeros(len(U))]
        self.rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, oob_score=True,
                                         n_jobs=-1, random_state=RANDOM_STATE).fit(X, s)
        oob = np.nan_to_num(self.rf.oob_decision_function_[:, 1], nan=0.0)
        self.cal = LogisticRegression(C=1e6).fit(oob.reshape(-1, 1), s)
        g_oob = self.cal.predict_proba(oob.reshape(-1, 1))[:, 1]
        self.c = float(np.clip(g_oob[s == 1].mean(), 1e-6, 1.0))
        self.n_p, self.n_u = len(Xp), len(U)
        self.prior_area = self.n_p * (1 - self.c) / (self.c * self.n_u)   # deposit-like share of area
        return self
    def score(self, X):
        g = self.cal.predict_proba(self.rf.predict_proba(X)[:, 1].reshape(-1, 1))[:, 1]
        return np.clip(g / self.c, 0, 1)

class MaxEnt:
    way, uses_labels = "3. Presence-background", True
    def __init__(self, beta=1.0):
        self.beta = beta
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        Bk = Xbg[r.choice(len(Xbg), size=min(MAXENT_BG, len(Xbg)), replace=False)]
        X = np.r_[Xp, Bk]; y = np.r_[np.ones(len(Xp)), np.zeros(len(Bk))]
        if HAVE_ELAPID:
            self.m = elapid.MaxentModel(feature_types=MAXENT_FEATURES, beta_multiplier=self.beta,
                                        n_cpus=max(1, (os.cpu_count() or 2) - 1),
                                        random_state=RANDOM_STATE).fit(X, y)
        else:   # IWLR equivalent (Fithian and Hastie 2013): linear + quadratic terms, heavy background weight
            self.lo, self.hi = X.min(0), X.max(0)
            self.m = LogisticRegression(penalty="l1", C=1.0 / self.beta, solver="liblinear", max_iter=2000)
            self.m.fit(self._f(X), y, sample_weight=np.r_[np.ones(len(Xp)), np.full(len(Bk), 100.0)])
        return self
    def _f(self, X):
        X = np.clip(X, self.lo, self.hi)
        return np.c_[X, X ** 2]
    def score(self, X):
        if HAVE_ELAPID:
            return np.asarray(self.m.predict(X)).ravel()
        return self.m.decision_function(self._f(X))

class IForest:
    way, uses_labels = "4. Unsupervised", False
    def fit(self, Xp, Xbg, ctx=None):
        self.m = IsolationForest(n_estimators=300, max_samples=256, n_jobs=-1,
                                 random_state=RANDOM_STATE).fit(Xbg)
        return self
    def score(self, X):
        return -self.m.score_samples(X)          # higher = more anomalous

class AutoEncoder:
    way, uses_labels = "4. Unsupervised", False
    def fit(self, Xp, Xbg, ctx=None):
        b = Xbg.shape[1]; z = max(2, b // 3); hdim = max(4, 2 * b)
        self.m = MLPRegressor(hidden_layer_sizes=(hdim, z, hdim), activation="tanh", alpha=1e-4,
                              max_iter=400, early_stopping=True, random_state=RANDOM_STATE).fit(Xbg, Xbg)
        return self
    def score(self, X):
        return np.mean((self.m.predict(X) - X) ** 2, axis=1)   # higher = poorly reconstructed

def _bench_negatives(Xp, Xbg, ctx):
    """Training-fold pseudo-absences when available, otherwise random cells farther than NEG_BUFFER_M
    from any training occurrence (one per occurrence)."""
    if ctx.get("Xneg") is not None:
        return ctx["Xneg"]
    if ctx.get("Xn") is not None and len(ctx["Xn"]) >= 5:
        return ctx["Xn"]
    d, _ = cKDTree(ctx["pos_xy"]).query(bg_train_xy)
    far = np.flatnonzero(d * M_PER_UNIT > NEG_BUFFER_M)
    r = np.random.default_rng(RANDOM_STATE)
    return Xbg[r.choice(far, size=min(len(Xp), len(far)), replace=False)]

class RFBenchmark:
    """Conventional supervised RF on occurrences versus pseudo-absences."""
    way, uses_labels = "Benchmark", True
    def fit(self, Xp, Xbg, ctx):
        Xneg = _bench_negatives(Xp, Xbg, ctx)
        self.m = RandomForestClassifier(n_estimators=500, min_samples_leaf=1, n_jobs=-1,
                                        random_state=RANDOM_STATE)
        self.m.fit(np.r_[Xp, Xneg], np.r_[np.ones(len(Xp)), np.zeros(len(Xneg))])
        return self
    def score(self, X):
        return self.m.predict_proba(X)[:, 1]

class _FixedBenchmark:
    """KNN or NB with fixed settings. Min-max scaling fitted on the training points
    (min-max of standardised values equals min-max of raw values), hyper-parameters fixed from Table 3."""
    way, uses_labels = "Benchmark", True
    def fit(self, Xp, Xbg, ctx):
        Xneg = _bench_negatives(Xp, Xbg, ctx)
        Xt = np.r_[Xp, Xneg]
        self.mm = MinMaxScaler().fit(Xt)
        self.m = self._make().fit(self.mm.transform(Xt), np.r_[np.ones(len(Xp)), np.zeros(len(Xneg))])
        return self
    def score(self, X):
        Z = np.clip(self.mm.transform(X), -0.5, 1.5)   # mild clamp outside the training range
        return self.m.predict_proba(Z)[:, 1]

class KNNBenchmark(_FixedBenchmark):
    def _make(self):
        return KNeighborsClassifier(**KNN_PARAMS)

class NBBenchmark(_FixedBenchmark):
    def _make(self):
        return GaussianNB(**NB_PARAMS)

MODELS = {   # name: (class, hyper-parameter grid or None)
    "OC-SVM":        (OCSVM, [{"nu": n, "gamma_mult": g} for n in OCSVM_NU for g in OCSVM_GAMMA]),
    "GMM density":   (GMMDensity, None),
    "Bagging-PU":    (BaggingPU, None),
    "Elkan-Noto RF": (ElkanNotoRF, None),
    "MaxEnt":        (MaxEnt, [{"beta": b} for b in MAXENT_BETA]),
    "Isolation Forest": (IForest, None),
    "Autoencoder":   (AutoEncoder, None),
    "KNN benchmark": (KNNBenchmark, None),
    "NB benchmark":  (NBBenchmark, None),
    "RF benchmark":  (RFBenchmark, None),
}
LABEL_MODELS = [n for n, (c, _) in MODELS.items() if c.uses_labels and c.way != "Benchmark"]
BENCH        = [n for n, (c, _) in MODELS.items() if c.way == "Benchmark"]
POS_ONLY     = [n for n in MODELS if n not in BENCH]          # the seven negative-free models
assert BASELINE in BENCH and DUAL_MODEL in LEAD_MODELS
print("MaxEnt backend:", "elapid " + elapid.__version__ if HAVE_ELAPID else "IWLR fallback")
