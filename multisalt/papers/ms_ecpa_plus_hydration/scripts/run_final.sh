#!/bin/bash
# Recompute every model result of Paper IV (ms-eCPA+, explicit ion hydration) with the
# published parameters, then its figures and tables. Run from
# papers/ms_ecpa_plus_hydration/scripts:
#     bash run_final.sh [step ...]
# steps (default: all): predict checks scatter figdata curves tables figs
#   predict  per-point predictions of the final model, ms-eCPA and the fits of the SI
#            (refit_iv.py predict; about 1 minute)
#   checks   colligative and density checks of the final model
#   scatter  inter-laboratory scatter of the fitted data
#   figdata  curves of Figures 1, 2, 8 and S1-S5
#   curves   water content of the vapor (Figure 6) and the critical curve (Figure 7);
#            about 5 minutes
#   tables   the tables of the main text and the SI, and tables/numbers.json
#   figs     every figure from results_cache/ (no model evaluations)
# Parameters: ../../../params/published/ms_ecpa_plus/{x56,binaries}.json. Data: GasBrineBench
# v1.1.1 (fetched on first use, see paths.py). Results go to ../results_cache, figures to
# ../figures, tables to ../tables. Needs the compiled library for the steps predict, checks,
# scatter, figdata and curves: bash ../../../ms_ecpa_plus/fortran/build.sh
set -euo pipefail
mkdir -p logs
PY=${PYTHON:-python3}
STEPS=${*:-predict checks scatter figdata curves tables figs}
for s in $STEPS; do
    echo "== $s"
    case $s in
    predict) $PY make_predictions.py > logs/make_predictions.log 2>&1 ;;
    checks)  $PY checks.py > logs/checks.log 2>&1 ;;
    scatter) $PY scatter.py > logs/scatter.log 2>&1 ;;
    figdata) $PY figdata.py > logs/figdata.log 2>&1 ;;
    curves)  $PY fig_yh2o_paper.py --force > logs/fig_yh2o_paper.log 2>&1
             $PY critical_curve.py --force > logs/critical_curve.log 2>&1 ;;
    tables)  $PY make_tables.py > logs/make_tables.log 2>&1
             $PY make_tab_bincoef.py > logs/make_tab_bincoef.log 2>&1 ;;
    figs)    for f in make_figures.py fig_gas_dumbbell.py fig_tp_maps.py fig_binary_dumbbell.py \
                      fig_persalt_dumbbell.py fig_summary_dumbbell.py toc_before_after.py; do
                 $PY $f > logs/$f.log 2>&1 || echo "  $f FAILED"
             done
             $PY fig_yh2o_paper.py > logs/fig_yh2o_paper_plot.log 2>&1 || echo "  fig_yh2o_paper FAILED"
             $PY critical_curve.py --plot-only > logs/critical_curve_plot.log 2>&1 || echo "  critical_curve FAILED" ;;
    *) echo "unknown step $s"; exit 2 ;;
    esac
done
