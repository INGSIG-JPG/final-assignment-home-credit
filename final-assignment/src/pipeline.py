"""Pipeline completo y reproducible: datos -> EDA -> modelos -> evaluación -> impacto.

Uso:   python -m src.pipeline
Salidas: outputs/figures, outputs/tables, outputs/model_results/metrics.json
El notebook usa estas mismas funciones paso a paso (para mostrar cada etapa).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import business as biz
from . import config as cfg
from . import modeling as mdl
from . import preprocessing as prep
from . import visualization as viz


# ------------------------------------------------------------------------ EDA
def run_eda(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> dict:
    """Genera tablas y figuras del EDA; devuelve las lecturas (insights) de cada grupo."""
    cfg.ensure_dirs()
    ins = {}
    prep.dtype_table(df_raw).to_csv(cfg.TAB_DIR / "diccionario_tipos_nulos.csv")
    q = prep.quality_report(df_raw)
    q["anomalies"].to_csv(cfg.TAB_DIR / "anomalias.csv", index=False)
    q["rare_categories"].to_csv(cfg.TAB_DIR / "categorias_raras.csv", index=False)
    q["missing_top"].to_csv(cfg.TAB_DIR / "nulos_por_variable.csv")

    ins["target"] = viz.plot_target_distribution(df_raw)
    ins["missing"] = viz.plot_missing(df_raw)
    ins["education"] = viz.plot_default_rate_by_category(df_clean, "NAME_EDUCATION_TYPE", "03_impago_educacion", "nivel educativo")
    ins["income_type"] = viz.plot_default_rate_by_category(df_clean, "NAME_INCOME_TYPE", "04_impago_tipo_ingreso", "tipo de ingreso")
    ins["contract"] = viz.plot_default_rate_by_category(df_clean, "NAME_CONTRACT_TYPE", "05_impago_tipo_contrato", "tipo de contrato")
    ins["ext_source"] = viz.plot_rate_by_bins(df_clean, "EXT_SOURCE_MEAN", "06_impago_ext_source", "puntaje externo promedio (EXT_SOURCE)")
    ins["age"] = viz.plot_rate_by_bins(df_clean, "AGE_YEARS", "07_impago_edad", "edad", unit="años")
    ins["credit_income"] = viz.plot_rate_by_bins(df_clean, "CREDIT_INCOME_RATIO", "07b_impago_credito_ingreso", "ratio crédito/ingreso", unit="veces el ingreso anual")
    ins["ext_dist"] = viz.plot_distribution_by_target(df_clean, "EXT_SOURCE_MEAN", "07c_dist_ext_source", "puntaje externo promedio")
    ins["corr"] = viz.plot_target_correlations(df_clean)
    return ins


# ------------------------------------------------------------ modelos/evaluación
def fit_and_evaluate(df_feat: pd.DataFrame, verbose: bool = True) -> dict:
    X_tr, X_te, y_tr, y_te = prep.split_data(df_feat)
    cat, num = prep.feature_lists(df_feat)
    credit_te = df_feat.loc[X_te.index, "AMT_CREDIT"].values if "AMT_CREDIT" in df_feat else np.ones(len(X_te))
    credit_tr = df_feat.loc[X_tr.index, "AMT_CREDIT"].values if "AMT_CREDIT" in df_feat else np.ones(len(X_tr))

    res = {"X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te, "cat": cat, "num": num,
           "credit_tr": credit_tr, "credit_te": credit_te}
    t0 = time.time()

    dummy = mdl.make_dummy().fit(X_tr[num].fillna(0), y_tr)
    res["p_dummy"] = dummy.predict_proba(X_te[num].fillna(0))[:, 1]

    for key, maker in (("base", mdl.make_baseline), ("main", mdl.make_main)):
        if verbose:
            print(f"[{time.time()-t0:5.0f}s] Validación cruzada ({cfg.CV_FOLDS} pliegues): {key}")
        aucs, oof = mdl.cross_validate_oof(lambda m=maker: m(cat, num), X_tr, y_tr)
        model = maker(cat, num).fit(X_tr, y_tr)
        res[f"cv_{key}"] = aucs
        res[f"oof_{key}"] = oof
        res[f"model_{key}"] = model
        res[f"p_{key}"] = model.predict_proba(X_te)[:, 1]
        if verbose:
            print(f"           CV AUC {aucs.mean():.4f} ± {aucs.std():.4f} | prueba {mdl.evaluate(y_te, res['p_'+key])['roc_auc']:.4f}")
    return res


def compute_impact(res: dict) -> dict:
    """Elige el umbral con predicciones OOF (entrenamiento) y lo evalúa en prueba."""
    base = cfg.SCENARIOS["Base"]
    sw_oof = biz.sweep(res["y_tr"], res["oof_main"], res["credit_tr"], **base)
    frac = biz.best_fraction(sw_oof)
    if frac == 0.0:  # si no crea valor, se usa un umbral exploratorio del 10 % y se advierte en el informe
        frac = 0.10
        res["policy_creates_value_in_oof"] = False
    else:
        res["policy_creates_value_in_oof"] = True
    res["frac"] = frac
    res["sweep_test_base"] = biz.sweep(res["y_te"], res["p_main"], res["credit_te"], **base)
    res["scen_main"] = biz.scenario_table(res["y_te"], res["p_main"], res["credit_te"], frac)
    res["scen_base"] = biz.scenario_table(res["y_te"], res["p_base"], res["credit_te"], frac)
    res["break_even_margin"] = biz.break_even_margin(res["y_te"], res["p_main"], res["credit_te"], frac,
                                                    base["lgd"], base["realization"])
    res["conf"] = mdl.top_fraction_metrics(res["y_te"], res["p_main"], frac)
    res["gains_main"] = mdl.gains_table(res["y_te"], res["p_main"])
    res["gains_base"] = mdl.gains_table(res["y_te"], res["p_base"])
    return res


def make_model_figures(res: dict) -> None:
    viz.plot_roc(res["y_te"], {"Baseline (reg. logística)": res["p_base"], "Modelo principal (Gradient Boosting)": res["p_main"]})
    viz.plot_gains(res["gains_main"], res["gains_base"], res["frac"])
    viz.plot_decile_default_rate(res["gains_main"])
    viz.plot_confusion(res["conf"])
    viz.plot_value_curve(res["sweep_test_base"], res["frac"])
    viz.plot_scenarios(res["scen_main"])


def assemble_metrics(df_raw, df_clean, res: dict, importance: pd.DataFrame, insights: dict | None = None) -> dict:
    u = prep.understand(df_raw)
    q = prep.quality_report(df_raw)
    ev_main, ev_base, ev_dummy = (mdl.evaluate(res["y_te"], res[k]) for k in ("p_main", "p_base", "p_dummy"))
    n_te = len(res["y_te"])
    scen = {}
    for _, r in res["scen_main"].iterrows():
        scen[r["escenario"]] = {k: float(r[k]) for k in ("lgd", "margin", "realization", "avoided_loss",
                                                          "lost_margin", "net_value", "per_1000_applications")}
        scen[r["escenario"]]["scaled_to_full_dataset"] = float(r["net_value"]) * u["n_rows"] / n_te
    scen_base_model = {r["escenario"]: float(r["net_value"]) for _, r in res["scen_base"].iterrows()}
    return {
        "data": {**u, "n_train": int(len(res["y_tr"])), "n_test": int(n_te), "n_features": len(res["cat"]) + len(res["num"]),
                 "n_features_cat": len(res["cat"]), "n_features_num": len(res["num"]),
                 "mean_credit": float(df_clean["AMT_CREDIT"].mean()) if "AMT_CREDIT" in df_clean else None,
                 "pct_ext_source_missing": float(df_clean[[c for c in df_clean if c.startswith("EXT_SOURCE_") and c[-1].isdigit()]].isna().any(axis=1).mean() * 100)
                 if any(c.startswith("EXT_SOURCE_") for c in df_clean) else None},
        "cv": {"folds": cfg.CV_FOLDS, "main_mean": float(res["cv_main"].mean()), "main_std": float(res["cv_main"].std()),
               "base_mean": float(res["cv_base"].mean()), "base_std": float(res["cv_base"].std())},
        "test": {"dummy": ev_dummy, "baseline": ev_base, "main": ev_main},
        "policy": {**{k: res["conf"][k] for k in res["conf"]}, "chosen_on": "predicciones fuera de pliegue (entrenamiento), escenario Base",
                   "creates_value_in_oof": res["policy_creates_value_in_oof"],
                   "default_rate_flagged": res["conf"]["precision"], "base_rate": float(np.mean(res["y_te"]))},
        "impact": {"scenarios": scen, "net_value_baseline_model": scen_base_model,
                   "break_even_margin": res["break_even_margin"], "assumptions": cfg.SCENARIOS},
        "top_features": importance.head(10)["variable"].tolist(),
        "top_features_drop": importance.head(10)["caida_auc"].round(4).tolist(),
        "gains_main": res["gains_main"].round(3).to_dict(orient="records"),
        "quality": {"n_cols_with_nulls": q["n_cols_with_nulls"], "n_cols_over_50pct_nulls": q["n_cols_over_50pct_nulls"],
                    "duplicated_rows": q["duplicated_rows"], "duplicated_ids": q["duplicated_ids"],
                    "anomalies": q["anomalies"].values.tolist()},
        "insights": insights or {},
        "seed": cfg.SEED,
    }


def save_all(metrics: dict, res: dict, importance: pd.DataFrame) -> None:
    cfg.ensure_dirs()
    with open(cfg.RES_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    importance.to_csv(cfg.TAB_DIR / "importancia_variables.csv", index=False)
    res["gains_main"].to_csv(cfg.TAB_DIR / "ganancias_por_decil_modelo.csv", index=False)
    res["gains_base"].to_csv(cfg.TAB_DIR / "ganancias_por_decil_baseline.csv", index=False)
    res["scen_main"].to_csv(cfg.TAB_DIR / "escenarios_impacto.csv", index=False)
    res["sweep_test_base"].to_csv(cfg.TAB_DIR / "valor_vs_umbral_base.csv", index=False)
    pd.DataFrame({"TARGET": res["y_te"].values, "score_main": res["p_main"], "score_baseline": res["p_base"]},
                 index=res["y_te"].index).to_csv(cfg.RES_DIR / "predicciones_prueba.csv", index_label="fila_original")


def main() -> dict:
    cfg.ensure_dirs()
    df_raw = prep.load_application()
    df_clean = prep.add_features(prep.clean(df_raw))
    ins = run_eda(df_raw, df_clean)
    res = compute_impact(fit_and_evaluate(df_clean))
    importance = mdl.permutation_importance_raw(res["model_main"], res["X_te"], res["y_te"])
    viz.plot_importance(importance)
    make_model_figures(res)
    ins['decile'] = viz.plot_decile_default_rate(res['gains_main'])
    metrics = assemble_metrics(df_raw, df_clean, res, importance, ins)
    save_all(metrics, res, importance)
    print(json.dumps({k: metrics[k] for k in ("cv", "test")}, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    main()
