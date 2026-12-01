# Training and model selection.
# We split by sentence, choose settings with cross validation on the training data only, and test once.

import numpy as np
from sklearn.model_selection import train_test_split
import config
from feature_extraction import FeatureExtractor, make_gates
from kernel_generation import compute_kernels
from adaptive_mkl import SAMKLClassifier
from svm_classifier import KernelSVM, TfidfClassifier, LexiconNegationRule, MajorityClass
from evaluation import compute_metrics, negated_subset_metrics

# Feature settings: the original report, our improved version, and a version with negation switched off.
FEATS_REPORT = dict(negation_aware=True, polarity_labels=False, neg_tag=False, local_ctx=False, lex_tokens=False)
FEATS_PROPOSED = dict(negation_aware=True, polarity_labels=True, neg_tag=True, local_ctx=True, lex_tokens=True,
                      neg_v2=True, drop_cues=True)
FEATS_NO_NEG = dict(negation_aware=False, polarity_labels=True, neg_tag=False, local_ctx=True, lex_tokens=True)


# 80/20 split by sentence, so one sentence never ends up in both train and test. It keeps the label balance.
def split_by_sentence(instances, test_size=config.TEST_SIZE, seed=config.SEED):
    sids = sorted({i.sent_id for i in instances}, key=str)
    labs = {}
    for i in instances:
        labs.setdefault(i.sent_id, []).append(i.label)
    strat = [sorted(set(labs[s]), key=lambda l: (-labs[s].count(l), l))[0] for s in sids]
    try:
        a, b = train_test_split(sids, test_size=test_size, random_state=seed, stratify=strat)
    except ValueError:
        a, b = train_test_split(sids, test_size=test_size, random_state=seed)
    a = set(a)
    return [i for i in instances if i.sent_id in a], [i for i in instances if i.sent_id not in a]


# Holds the features and kernels of one experiment, so they are built only once.
class Context:

    def gates_train(self, mask=None, floor=None):
        g = make_gates(self.Ftr, self.floor if floor is None else floor)
        return g if mask is None else g[:, list(mask)]

    def gates_test(self, name, mask=None, floor=None):
        g = make_gates(self.Fte[name], self.floor if floor is None else floor)
        return g if mask is None else g[:, list(mask)]


# Cross validation folds, also split by sentence.
def cv_splits(train, k=config.CV_FOLDS, seed=config.SEED):
    rng = np.random.RandomState(seed)
    sids = sorted({i.sent_id for i in train}, key=str)
    rng.shuffle(sids)
    fold_of = {s: n % k for n, s in enumerate(sids)}
    f = np.array([fold_of[i.sent_id] for i in train])
    return [(np.where(f != n)[0], np.where(f == n)[0]) for n in range(k)]


# Builds the features and kernels for the training set and for every test set.
def make_context(train, tests, feat_opts, gate_floor=config.GATE_FLOOR):
    ctx = Context()
    ctx.train, ctx.tests, ctx.opts, ctx.floor = train, tests, feat_opts, gate_floor
    ctx.ytr = np.array([i.label for i in train])
    ctx.fe = FeatureExtractor(**feat_opts).fit(train)
    ctx.Ftr = ctx.fe.transform(train)
    ctx.Ktr = compute_kernels(ctx.Ftr)
    ctx.Fte, ctx.Kte, ctx.yte = {}, {}, {}
    for name, t in tests.items():
        ctx.Fte[name] = ctx.fe.transform(t)
        ctx.Kte[name] = compute_kernels(ctx.Ftr, ctx.Fte[name])[1]
        ctx.yte[name] = np.array([i.label for i in t])
    ctx.folds = cv_splits(train)
    return ctx


# Selection score: 0.9 accuracy plus 0.1 macro F1.
def _score(y, pred):
    m = compute_metrics(y, pred)
    w = config.SELECT_ACC_WEIGHT
    return w * m["accuracy"] + (1 - w) * m["macro_f1"]


# Tries all settings with cross validation and trains the final model with the best one.
# When two settings score almost the same we prefer the simpler one.
def select_samkl(ctx, mode, mask=(0, 1, 2), max_iter=3, c_grid=config.C_GRID_SAMKL, use_gates=True,
                 cw_grid=(None, "balanced")):
    mask = list(mask)
    K = ctx.Ktr[mask]
    floors = (config.GATE_FLOOR, 1.0) if (mode == "gate" and use_gates) else (1.0,)
    scores, trace = {}, []
    for floor in floors:
        gates_all = (ctx.gates_train(mask, floor) if mode == "gate" else None)
        for cw in cw_grid:
            for C in c_grid:
                per_iter = {}
                for (f, v) in ctx.folds:
                    m = SAMKLClassifier(C=C, max_iter=max_iter, mode=mode, class_weight=cw).fit(
                        K[:, f][:, :, f], ctx.ytr[f], None if gates_all is None else gates_all[f])
                    for it in range(1, m.n_states + 1):
                        pred = m.predict(K[:, v][:, :, f], it, None if gates_all is None else gates_all[v])
                        mm = compute_metrics(ctx.ytr[v], pred)
                        per_iter.setdefault(it, []).append((mm["accuracy"], mm["macro_f1"]))
                for it, vals in per_iter.items():
                    a, f1 = np.mean(vals, 0)
                    scores[(C, str(cw), floor, it)] = (config.SELECT_ACC_WEIGHT * a + (1 - config.SELECT_ACC_WEIGHT) * f1, cw)
                    trace.append(dict(C=C, class_weight=str(cw), gate_floor=floor, iteration=it,
                                      val_accuracy=a, val_macro_f1=f1))
    best_key = max(scores, key=lambda k: (round(scores[k][0] / 0.002), k[2], -k[0], -k[3]))
    C, _, floor, it = best_key; cw = scores[best_key][1]
    gates_all = (ctx.gates_train(mask, floor) if mode == "gate" else None)
    final = SAMKLClassifier(C=C, max_iter=it, mode=mode, class_weight=cw).fit(K, ctx.ytr, gates_all)
    final.floor = floor
    return final, dict(C=C, n_iter=it, class_weight=str(cw), gate_floor=floor,
                       cv_score=round(float(scores[best_key][0]), 4)), trace, mask


# Predictions of a trained SAMKL model on one test set.
def predict_samkl(model, ctx, test_name, mask, mode):
    Kx = ctx.Kte[test_name][mask]
    gx = ctx.gates_test(test_name, mask, model.floor) if mode == "gate" else None
    return model.predict(Kx, model.n_states, gx)


# Picks the best pair of C and class weight by cross validation.
def _cv_pick(ctx, make_model, fit_predict, grid):
    best = (-1, None)
    for (C, cw) in grid:
        sc = np.mean([_score(ctx.ytr[v], fit_predict(make_model(C, cw), f, v)) for (f, v) in ctx.folds])
        if sc > best[0] + 0.002:
            best = (sc, (C, cw))
    return best[1]


# Selection for the single kernel and uniform multi kernel SVMs.
def select_kernel_svm(ctx, weights, c_grid=config.C_GRID):
    K = ctx.Ktr
    grid = [(C, cw) for C in c_grid for cw in (None, "balanced")]
    fp = lambda m, f, v: m.fit(K[:, f][:, :, f], ctx.ytr[f]).predict(K[:, v][:, :, f])
    C, cw = _cv_pick(ctx, lambda C, cw: KernelSVM(weights, C, cw), fp, grid)
    return KernelSVM(weights, C, cw).fit(K, ctx.ytr), dict(C=C, class_weight=str(cw))


# Selection for the TF IDF baselines.
def select_tfidf(ctx, kind, c_grid=(0.1, 1, 10)):
    from scipy import sparse
    X = sparse.hstack([ctx.Ftr["word"], ctx.Ftr["char"]]).tocsr()
    grid = [(C, cw) for C in c_grid for cw in (None, "balanced")]
    fp = lambda m, f, v: m._make().fit(X[f], ctx.ytr[f]).predict(X[v])
    C, cw = _cv_pick(ctx, lambda C, cw: TfidfClassifier(kind, C, cw), fp, grid)
    return TfidfClassifier(kind, C, cw).fit(ctx.Ftr, ctx.ytr), dict(C=C, class_weight=str(cw))

# The ten models we compare.
MODEL_ORDER = ["SVM-Word (K1)", "SVM-Char (K2)", "SVM-Graph (K3)", "Uniform-MKL SVM",
               "SAMKL (report version)", "SAMKL+ (proposed)",
               "TF-IDF + LogReg", "TF-IDF + Linear SVM", "Lexicon + negation rule", "Majority class"]


# Trains and tests all ten models for one split.
def run_models(exp, seed, train, tests, ctx_report=None, ctx_prop=None, models=MODEL_ORDER, verbose=True,
               proposed_settings=None):
    ctx_prop = ctx_prop or make_context(train, tests, FEATS_PROPOSED)
    rows, preds, extras = [], {}, {"traces": {}, "settings": {}, "gamma": {}}

    # Saves the metrics of one model, including its accuracy on negated sentences.
    def record(model, pred_by_test, **info):
        for tn, pr in pred_by_test.items():
            y = ctx_prop.yte[tn]
            has_neg = ctx_prop.Fte[tn]["has_neg"]
            row = dict(experiment=exp, test_set=tn, seed=seed, model=model, **compute_metrics(y, pr),
                       **negated_subset_metrics(y, pr, has_neg), **info)
            rows.append(row); preds[(model, tn)] = pr
        if verbose:
            accs = " ".join(f"{r['test_set']}:{r['accuracy']:.3f}/{r['macro_f1']:.3f}" for r in rows[-len(pred_by_test):])
            print(f"    {model:26s} acc/F1  {accs}   {info}")

    for name in models:
        if name == "SVM-Word (K1)":
            m, inf = select_kernel_svm(ctx_prop, (1, 0, 0)); record(name, {t: m.predict(ctx_prop.Kte[t]) for t in tests}, **inf)
        elif name == "SVM-Char (K2)":
            m, inf = select_kernel_svm(ctx_prop, (0, 1, 0)); record(name, {t: m.predict(ctx_prop.Kte[t]) for t in tests}, **inf)
        elif name == "SVM-Graph (K3)":
            m, inf = select_kernel_svm(ctx_prop, (0, 0, 1)); record(name, {t: m.predict(ctx_prop.Kte[t]) for t in tests}, **inf)
        elif name == "Uniform-MKL SVM":
            m, inf = select_kernel_svm(ctx_prop, (1 / 3, 1 / 3, 1 / 3)); record(name, {t: m.predict(ctx_prop.Kte[t]) for t in tests}, **inf)
        elif name == "SAMKL (report version)":
            ctx_report = ctx_report or make_context(train, tests, FEATS_REPORT)
            m, inf, tr, mask = select_samkl(ctx_report, "switch", max_iter=4)
            extras["traces"][name] = tr
            pr = {t: predict_samkl(m, ctx_report, t, mask, "switch") for t in tests}
            record(name, pr, **inf)
            extras["gamma"][name] = m.mean_gamma(); extras["settings"][name] = inf
        elif name == "SAMKL+ (proposed)":
            if proposed_settings is not None:
                m, inf, tr, mask = fit_samkl_fixed(ctx_prop, proposed_settings), dict(proposed_settings), [], [0, 1, 2]
            else:
                m, inf, tr, mask = select_samkl(ctx_prop, "gate", max_iter=3)
            extras["traces"][name] = tr
            record(name, {t: predict_samkl(m, ctx_prop, t, mask, "gate") for t in tests}, **inf)
            extras["gamma"][name] = m.mean_gamma(); extras["settings"][name] = inf
            extras["proposed_model"] = m
        elif name == "TF-IDF + LogReg":
            m, inf = select_tfidf(ctx_prop, "logreg"); record(name, {t: m.predict(ctx_prop.Fte[t]) for t in tests}, **inf)
        elif name == "TF-IDF + Linear SVM":
            m, inf = select_tfidf(ctx_prop, "svm"); record(name, {t: m.predict(ctx_prop.Fte[t]) for t in tests}, **inf)
        elif name == "Lexicon + negation rule":
            r = LexiconNegationRule(True); record(name, {t: r.predict_instances(tests[t]) for t in tests})
        elif name == "Majority class":
            m = MajorityClass().fit(ctx_prop.ytr); record(name, {t: m.predict(len(tests[t])) for t in tests})
    extras["ctx_prop"] = ctx_prop
    return rows, preds, extras


# Ablation study: remove one part at a time and see how much the score drops.
def run_ablation(exp, seed, train, tests, ctx_prop=None, proposed_rows=None, verbose=True):
    ctx_prop = ctx_prop or make_context(train, tests, FEATS_PROPOSED)
    rows = []

    def add(name, ctx, mode, mask, use_gates, **kw):
        m, inf, tr, mk = select_samkl(ctx, mode, mask=mask, max_iter=kw.get("max_iter", 3), use_gates=use_gates)
        for t in tests:
            pr = predict_samkl(m, ctx, t, mk, mode)
            rows.append(dict(experiment=exp, test_set=t, seed=seed, model=name,
                             **compute_metrics(ctx.yte[t], pr),
                             **negated_subset_metrics(ctx.yte[t], pr, ctx_prop.Fte[t]["has_neg"]), **inf))
        if verbose:
            print(f"    {name:28s} acc={rows[-1]['accuracy']:.3f} macroF1={rows[-1]['macro_f1']:.3f}  {inf}")

    if proposed_rows:
        for r in proposed_rows:
            rows.append({**r, "model": "Complete proposed model"})
    else:
        add("Complete proposed model", ctx_prop, "gate", (0, 1, 2), True)
    ctx_nn = make_context(train, tests, FEATS_NO_NEG)
    add("w/o negation awareness", ctx_nn, "gate", (0, 1, 2), True)
    add("w/o graph kernel", ctx_prop, "gate", (0, 1), True)
    add("w/o character kernel", ctx_prop, "gate", (0, 2), True)
    add("w/o adaptive weighting", ctx_prop, "gate", (0, 1, 2), False, max_iter=1)
    return rows

# Representation ladder: add the improvements one by one and watch the accuracy.
LADDER = [
    ("L0 report features (Type,POS graph + plain text)", FEATS_REPORT),
    ("L1 + polarity-aware node labels", dict(FEATS_REPORT, polarity_labels=True)),
    ("L2 + negation-tagged words", dict(FEATS_REPORT, polarity_labels=True, neg_tag=True)),
    ("L3 + aspect-local context", dict(FEATS_REPORT, polarity_labels=True, neg_tag=True, local_ctx=True)),
    ("L4 + lexicon polarity evidence", dict(FEATS_REPORT, polarity_labels=True, neg_tag=True, local_ctx=True, lex_tokens=True)),
    ("L5 + improved negation handling (proposed)", FEATS_PROPOSED),
]


# Runs the same equal weight SVM on each step of the ladder.
def run_feature_ladder(exp, seed, train, tests, verbose=True):
    rows = []
    for name, opts in LADDER:
        ctx = make_context(train, tests, opts)
        m, inf = select_kernel_svm(ctx, (1 / 3, 1 / 3, 1 / 3))
        for t in tests:
            pr = m.predict(ctx.Kte[t])
            rows.append(dict(experiment=exp, test_set=t, seed=seed, model=name, **compute_metrics(ctx.yte[t], pr),
                             **negated_subset_metrics(ctx.yte[t], pr, ctx.Fte[t]["has_neg"]), **inf))
        if verbose:
            print(f"    {name:52s} acc={rows[-1]['accuracy']:.3f} macroF1={rows[-1]['macro_f1']:.3f}")
    return rows


# For the transfer tests we choose settings by training on one domain and validating on the other.
def select_by_domain_shift(domains, max_iter=3, floors=(1.0, 0.5, 0.3, 0.1), c_grid=config.C_GRID_SAMKL,
                           cw_grid=(None, "balanced")):
    scores = {}
    names = list(domains)
    for a in names:
        for b in names:
            if a == b:
                continue
            ctx = make_context(domains[a], {"val": domains[b]}, FEATS_PROPOSED)
            for floor in floors:
                g_tr = ctx.gates_train(None, floor)
                for cw in cw_grid:
                    for C in c_grid:
                        m = SAMKLClassifier(C=C, max_iter=max_iter, mode="gate", class_weight=cw).fit(ctx.Ktr, ctx.ytr, g_tr)
                        for it in range(1, m.n_states + 1):
                            pr = m.predict(ctx.Kte["val"], it, ctx.gates_test("val", None, floor))
                            mm = compute_metrics(ctx.yte["val"], pr)
                            scores.setdefault((C, str(cw), floor, it), []).append(
                                config.SELECT_ACC_WEIGHT * mm["accuracy"] + (1 - config.SELECT_ACC_WEIGHT) * mm["macro_f1"])
    avg = {k: float(np.mean(v)) for k, v in scores.items() if len(v) == len(names) * (len(names) - 1)}
    best = max(avg, key=lambda k: (round(avg[k] / 0.002), k[2], -k[0], -k[3]))
    C, cw, floor, it = best
    return dict(C=C, class_weight=cw, gate_floor=floor, n_iter=it, shift_cv_score=round(avg[best], 4)), avg


# Trains SAMKL+ with settings that are already chosen.
def fit_samkl_fixed(ctx, settings):
    cw = None if settings["class_weight"] == "None" else settings["class_weight"]
    g = ctx.gates_train(None, settings["gate_floor"])
    m = SAMKLClassifier(C=settings["C"], max_iter=settings["n_iter"], mode="gate", class_weight=cw).fit(ctx.Ktr, ctx.ytr, g)
    m.floor = settings["gate_floor"]
    return m
