# Connects all the steps. run_all() runs the whole project from data loading to logging.
# AspectSentimentPredictor is used for the live demo.

import os, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

import config, utils
import data_loader as dl
import preprocessing as prep
import aspect_extraction as ae
import training as tr
import evaluation as ev
import visualization as viz
from feature_extraction import make_gates
from kernel_generation import compute_kernels
from graph_construction import build_aspect_graph
from negation_detection import analyse_negation

# Numbers from our first report, used in the final comparison table.
REPORT_V1 = {"laptop": {"accuracy": 0.635, "macro_f1": 0.608}, "restaurant": {"accuracy": 0.690, "macro_f1": 0.586}}


# Saves a table as a csv file in the results folder.
def _save_table(df, name):
    utils.ensure_dirs()
    df.to_csv(os.path.join(config.RESULTS_DIR, name), index=False)
    return df


# Mean and standard deviation over the random splits.
def _agg(rows, group=("experiment", "test_set", "model")):
    df = pd.DataFrame(rows)
    cols = ["accuracy", "precision", "recall", "macro_f1", "weighted_f1", "neg_accuracy", "neg_macro_f1"]
    g = df.groupby(list(group), sort=False)[cols]
    out = g.mean().add_suffix("").reset_index()
    std = g.std().fillna(0).add_suffix("_std").reset_index()
    return out.merge(std, on=list(group))


# Shows each number as mean plus or minus standard deviation.
def pretty(df, cols=("accuracy", "precision", "recall", "macro_f1")):
    out = df[[c for c in ("experiment", "test_set", "model") if c in df.columns]].copy()
    for c in cols:
        out[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(df[c], df[c + "_std"])]
    return out


# Runs everything and returns all results in one dictionary.
def run_all(n_splits=config.N_SPLITS, do_transfer=True, do_data_study=True, show=True):
    t0 = time.time()
    utils.set_seed(); utils.ensure_dirs()
    R = {}

    # Step 1: load all the datasets.
    print("== 1. Loading data"); paths = dl.prepare_data_dir()
    dfs = {"SemEval Laptop": dl.load_semeval(paths, "laptop"), "SemEval Restaurant": dl.load_semeval(paths, "restaurant"),
           "Cross-domain (10 domains)": dl.load_cross_domain(paths)}
    if "customer" in paths: dfs["Customer sentiment"] = dl.load_customer_sentiment(paths)
    if "amazon" in paths:   dfs["Amazon reviews (weak)"] = dl.load_amazon(paths)
    if "earphones" in paths: dfs["Earphones reviews (weak)"] = dl.load_earphones(paths)
    stats = _save_table(dl.dataset_statistics(dfs), "table_dataset_statistics.csv"); R["dataset_stats"] = stats
    print(stats.to_string(index=False))
    viz.plot_label_distribution(dfs, show=show)
    inst = {k: prep.build_instances(v) for k, v in dfs.items()}
    LAP, RES = inst["SemEval Laptop"], inst["SemEval Restaurant"]

    # Step 2: check how good our automatic aspect finder is.
    print("== 2. Automatic aspect identification vs gold SemEval aspects")
    ext = []
    for name, ins in (("Laptop", LAP), ("Restaurant", RES)):
        docs, spans = {}, {}
        for i in ins:
            docs[i.sentence] = i.doc; spans.setdefault(i.sentence, []).append((i.start, i.end))
        e = ae.evaluate_extraction(ins, {"docs": docs, "spans": spans}); ext.append({"domain": name, **e})
    R["aspect_extraction"] = _save_table(pd.DataFrame(ext), "table_aspect_extraction.csv"); print(R["aspect_extraction"].round(3).to_string(index=False))

    # One seed for each random split.
    seeds = [config.SEED + k for k in range(n_splits)]
    main_rows, abl_rows, lad_rows, details = [], [], [], {}
    # Step 3: the main experiments, repeated on several random splits.
    for dom, ins in (("Laptop", LAP), ("Restaurant", RES)):
        for si, seed in enumerate(seeds):
            print(f"== 3. {dom} | split {si + 1}/{n_splits} (seed {seed})")
            train, test = tr.split_by_sentence(ins, config.TEST_SIZE, seed)
            print(f"   train={len(train)} test={len(test)} instances")
            rows, preds, ex = tr.run_models(dom, seed, train, {"test": test})
            main_rows += rows
            print("   -- ablation study")
            abl_rows += tr.run_ablation(dom, seed, train, {"test": test}, ex["ctx_prop"],
                                        [r for r in rows if r["model"] == "SAMKL+ (proposed)"])
            print("   -- representation ladder")
            lad_rows += tr.run_feature_ladder(dom, seed, train, {"test": test})
            # Keep the first split for the figures and the error analysis.
            if si == 0:
                details[dom] = dict(preds=preds, extras=ex, test=test, train=train)
    R["rows_main"], R["rows_ablation"], R["rows_ladder"] = main_rows, abl_rows, lad_rows

    main = _agg(main_rows); abl = _agg(abl_rows); lad = _agg(lad_rows)
    for name, df in (("table_main_results.csv", main), ("table_ablation.csv", abl), ("table_representation_ladder.csv", lad)):
        _save_table(df, name)
    pd.DataFrame(main_rows).to_csv(os.path.join(config.RESULTS_DIR, "raw_main_rows.csv"), index=False)
    R["main"], R["ablation"], R["ladder"] = main, abl, lad

    # Step 4: figures for the main experiments.
    print("== 4. Figures")
    for dom in ("Laptop", "Restaurant"):
        d = main[main.experiment == dom]
        viz.plot_model_comparison(d, "accuracy", f"{dom}: accuracy of all models (mean over {n_splits} splits)", f"fig_{dom.lower()}_accuracy.png", show)
        viz.plot_model_comparison(d, "macro_f1", f"{dom}: macro-F1 of all models", f"fig_{dom.lower()}_macro_f1.png", show)
        a = abl[abl.experiment == dom]
        viz.plot_ablation(a, "accuracy", f"{dom}: ablation study (accuracy)", f"fig_{dom.lower()}_ablation_acc.png", show)
        viz.plot_ablation(a, "macro_f1", f"{dom}: ablation study (macro-F1)", f"fig_{dom.lower()}_ablation_f1.png", show)
        l = lad[lad.experiment == dom]
        viz.plot_ablation(l.assign(model=[m.split(" (")[0] if "proposed" not in m else m for m in l["model"]]),
                          "accuracy", f"{dom}: effect of each representation improvement (accuracy)", f"fig_{dom.lower()}_ladder.png", show)
        det = details[dom]; y = det["extras"]["ctx_prop"].yte["test"]
        for mname in ("SAMKL+ (proposed)", "SAMKL (report version)"):
            cm = ev.confusion(y, det["preds"][(mname, "test")])
            viz.plot_confusion(cm, f"{dom}: {mname}", f"fig_{dom.lower()}_cm_{'proposed' if 'proposed' in mname else 'report'}.png", show)
        pc = ev.per_class_report(y, det["preds"][("SAMKL+ (proposed)", "test")])
        _save_table(pc, f"table_per_class_{dom.lower()}.csv"); R[f"per_class_{dom}"] = pc
        tc = pd.DataFrame(det["extras"]["traces"].get("SAMKL+ (proposed)", []))
        if len(tc):
            best = tc[(tc.gate_floor == tc.gate_floor.min()) & (tc.class_weight == "balanced")]
            viz.plot_training_curves(best, f"{dom}: cross-validated curves of SAMKL+ (balanced, gated)", f"fig_{dom.lower()}_training_curves.png", show)
    gam = {f"{d} / {m}": details[d]["extras"]["gamma"][m] for d in details for m in ("SAMKL+ (proposed)",)}
    viz.plot_kernel_weights(gam, show=show)
    neg_tab = main[main.model.isin(["SVM-Word (K1)", "SVM-Graph (K3)", "Uniform-MKL SVM", "SAMKL (report version)", "SAMKL+ (proposed)"])]
    for dom in ("Laptop", "Restaurant"):
        viz.plot_negation_effect(neg_tab[neg_tab.experiment == dom], f"fig_{dom.lower()}_negated_subset.png", show)

    # Step 5: train on SemEval and test on the three other datasets.
    if do_transfer:
        print("== 5. Out-of-domain transfer: train on SemEval Laptop+Restaurant, test on 3 other datasets")
        tests = {"cross-domain": inst["Cross-domain (10 domains)"]}
        if "Customer sentiment" in inst: tests["customer"] = inst["Customer sentiment"]
        if "Amazon reviews (weak)" in inst: tests["amazon (weak labels)"] = inst["Amazon reviews (weak)"]
        if "Earphones reviews (weak)" in inst: tests["earphones (weak labels)"] = inst["Earphones reviews (weak)"]
        t_rows, shift_settings = [], []
        # Transfer is the slowest part, so we use at most two splits.
        for si, seed in enumerate(seeds[:2]):
            l_tr, _ = tr.split_by_sentence(LAP, config.TEST_SIZE, seed); r_tr, _ = tr.split_by_sentence(RES, config.TEST_SIZE, seed)
            print(f"   split {si + 1}/{min(n_splits, 2)}: selecting SAMKL+ settings by leave-one-domain-out validation")
            st, _ = tr.select_by_domain_shift({"laptop": l_tr, "restaurant": r_tr}); shift_settings.append(st); print("   ", st)
            rows, preds, ex = tr.run_models("Transfer", seed, l_tr + r_tr, tests, proposed_settings=st)
            t_rows += rows
        tt = _agg(t_rows); _save_table(tt, "table_transfer.csv"); R["transfer"] = tt; R["rows_transfer"] = t_rows
        R["shift_settings"] = shift_settings
        for tn in tests:
            viz.plot_model_comparison(tt[tt.test_set == tn], "accuracy", f"Transfer SemEval -> {tn}: accuracy", f"fig_transfer_{tn.split()[0]}_accuracy.png", show)

    # Step 6: does training on Laptop, Restaurant or both help?
    if do_data_study:
        print("== 6. Training-data study (split 1 only)")
        seed = seeds[0]; l_tr, l_te = tr.split_by_sentence(LAP, config.TEST_SIZE, seed); r_tr, r_te = tr.split_by_sentence(RES, config.TEST_SIZE, seed)
        tests = {"Laptop test": l_te, "Restaurant test": r_te}
        ds = []
        for name, trn in (("Laptop only", l_tr), ("Restaurant only", r_tr), ("Laptop + Restaurant", l_tr + r_tr)):
            ctx = tr.make_context(trn, tests, tr.FEATS_PROPOSED)
            m, inf, _, mk = tr.select_samkl(ctx, "gate", max_iter=4)
            for t in tests:
                ds.append(dict(training_data=name, test_set=t, n_train=len(trn), **ev.compute_metrics(ctx.yte[t], tr.predict_samkl(m, ctx, t, mk, "gate"))))
            print("   ", name, [(r["test_set"], round(r["accuracy"], 3)) for r in ds[-2:]])
        R["data_study"] = _save_table(pd.DataFrame(ds), "table_training_data_study.csv")

    # Step 7: compare our results with the numbers of the first report.
    cmp = []
    for dom in ("Laptop", "Restaurant"):
        m = main[(main.experiment == dom) & (main.model == "SAMKL+ (proposed)")].iloc[0]
        v1 = main[(main.experiment == dom) & (main.model == "SAMKL (report version)")].iloc[0]
        cmp.append({"domain": dom, "report accuracy": REPORT_V1[dom.lower()]["accuracy"], "report macro-F1": REPORT_V1[dom.lower()]["macro_f1"],
                    "SAMKL (report version, re-run) acc": v1["accuracy"], "SAMKL+ acc": m["accuracy"], "SAMKL+ macro-F1": m["macro_f1"],
                    "gain in accuracy (pts)": 100 * (m["accuracy"] - REPORT_V1[dom.lower()]["accuracy"])})
    R["summary"] = _save_table(pd.DataFrame(cmp), "table_summary_vs_report.csv"); print(R["summary"].round(3).to_string(index=False))

    # Step 8: send everything to Weights and Biases.
    print("== 8. Logging to Weights & Biases")
    allrows = pd.DataFrame(main_rows + [dict(r, experiment=r["experiment"] + "-ablation") for r in abl_rows]
                           + [dict(r, experiment=r["experiment"] + "-ladder") for r in lad_rows]
                           + (R["rows_transfer"] if do_transfer else []))
    utils.log_experiment_to_wandb(allrows)
    t = utils.Tracker().start("summary", {"n_splits": n_splits, "seed": config.SEED}, group="summary", tags=["summary"])
    for nm, df in (("main_results", main), ("ablation", abl), ("representation_ladder", lad), ("summary_vs_report", R["summary"])):
        t.log_table(nm, df)
    if do_transfer: t.log_table("transfer", R["transfer"])
    for f in sorted(os.listdir(config.RESULTS_DIR)):
        if f.endswith(".png"): t.log_image(f[:-4], os.path.join(config.RESULTS_DIR, f))
    t.finish()
    print(f"== finished in {(time.time() - t0) / 60:.1f} min;  results in {config.RESULTS_DIR}")
    R["details"] = details
    return R


# Used in the demo. It trains on all SemEval data and gives a sentiment for each aspect of a new sentence.
class AspectSentimentPredictor:
    def __init__(self, train_instances, settings=None):
        self.ctx = tr.make_context(train_instances, {}, tr.FEATS_PROPOSED)
        if settings is None:
            settings = dict(C=1, class_weight="balanced", gate_floor=0.3, n_iter=2)
        self.settings = settings
        self.model = tr.fit_samkl_fixed(self.ctx, settings)

    # Finds the aspects (or uses the ones we pass in) and builds the instances.
    def _instances(self, sentence, aspects=None):
        doc = prep.parse_sentences([sentence])[0]
        if aspects:
            spans = []
            for a in aspects:
                s = sentence.lower().find(a.lower())
                if s >= 0: spans.append((s, s + len(a), sentence[s:s + len(a)]))
        else:
            spans = ae.extract_aspects(doc) or [ae.fallback_aspect(doc)]
        out = []
        for (s, e, txt) in spans:
            idx = prep.char_span_to_tokens(doc, s, e)
            if idx:
                out.append(prep.Instance("demo", sentence, txt, s, e, None, "demo", doc, idx))
        return out

    # Runs the whole pipeline on one sentence.
    def predict(self, sentence, aspects=None):
        insts = self._instances(sentence, aspects)
        if not insts:
            return pd.DataFrame(columns=["aspect", "sentiment"])
        F = self.ctx.fe.transform(insts)
        Kx = compute_kernels(self.ctx.Ftr, F)[1]
        sc = self.model.scores(Kx, None, make_gates(F, self.model.floor))
        rows = []
        for k, i in enumerate(insts):
            G = F["graphs"][k]
            ops = [(d["word"], d["label"].split("|")[-1]) for _, d in G.nodes(data=True) if d["ntype"] == "OPINION"]
            neg_near = [d["word"] for _, d in G.nodes(data=True) if d["ntype"] == "NEGATION"]
            rows.append(dict(aspect=i.term, sentiment=config.LABELS[int(np.argmax(sc[k]))].capitalize(),
                             negation_cue_in_graph=", ".join(neg_near) or "-",
                             opinion_words=", ".join(f"{w}({p})" for w, p in ops) or "-",
                             score_neg=round(float(sc[k][0]), 2), score_neu=round(float(sc[k][1]), 2), score_pos=round(float(sc[k][2]), 2)))
        return pd.DataFrame(rows)

    # Draws the aspect graph of one aspect.
    def show_graph(self, sentence, aspect, name=None):
        inst = self._instances(sentence, [aspect])[0]
        G = build_aspect_graph(inst.doc, inst.aspect_idx, True, True, neg_v2=True)
        return viz.draw_aspect_graph(G, f'Aspect graph for "{aspect}" in: {sentence}', name)


# Lists test aspects that have a negation cue and were predicted wrongly.
def negation_error_table(R, domain="Laptop", k=30):
    det = R["details"][domain]; ctx = det["extras"]["ctx_prop"]
    pred = det["preds"][("SAMKL+ (proposed)", "test")]
    rows = []
    for j, (inst, p) in enumerate(zip(det["test"], pred)):
        G = ctx.Fte["test"]["graphs"][j]
        cues = [d["word"] for _, d in G.nodes(data=True) if d["ntype"] == "NEGATION"]
        if cues and p != inst.label:
            ops = ", ".join(f"{d['word']}({d['label'].split('|')[-1]})" for _, d in G.nodes(data=True) if d["ntype"] == "OPINION") or "-"
            rows.append(dict(aspect=inst.term, gold=inst.label, predicted=p, cues=", ".join(cues), opinion_words=ops, sentence=inst.sentence[:140]))
    df = pd.DataFrame(rows)
    print(f"{domain}: {len(df)} wrong predictions among instances whose aspect graph contains a negation cue")
    return df.head(k)
