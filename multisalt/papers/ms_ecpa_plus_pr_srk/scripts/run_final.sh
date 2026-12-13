#!/bin/bash
# Recompute every model result of the PR paper with the final models, then its figures and
# tables. Run from papers/ms_ecpa_plus_pr_srk/scripts:
#     bash run_final.sh [step ...]
# steps (default: all): model dhsol compare controls twophase boundary exact pureco2 jt
#                       infdil curves ch4iso yh2osalt revcf revyw phiscan foldspread si tables counts revtab figs
# Models: model_bind.py (ms_ecpa_plus.model.load, final parameters). Data: GasBrineBench
# v1.2.0 (gbb12.py fetches it on first use). Fits: ../fits. SRK and PR run in separate
# processes. Results go to ../results_cache, figures to ../figures, tables to ../tables.
# Needs the compiled libraries: bash ../../ms_ecpa_plus/fortran/build.sh and
# PLUS=1 bash ../../ms_ecpa_plus/pr/fortran/build.sh. About 15 minutes on a laptop.
set -euo pipefail
R=../results_cache
mkdir -p $R logs
STEPS=${*:-model dhsol compare controls twophase boundary exact pureco2 jt infdil curves ch4iso yh2osalt revcf revyw phiscan foldspread si tables counts revtab figs}
both() {   # both NAME CMD...  (CMD gets the model as $1 and the output path as $2)
    local name=$1; shift
    for m in srk pr; do "$@" $m $R/${name}_$m.json > logs/${name}_$m.log 2>&1 & done
    wait
    echo "  $name: $(for m in srk pr; do tail -1 logs/${name}_$m.log; done | tr '\n' ' ')"
}
for s in $STEPS; do
    echo "== $s"
    case $s in
    model)    both model python3 make_compare.py model ;;
    dhsol)    both dh_sol_truex python3 dh_sol_rows.py ;;
    compare)  python3 make_compare.py summarize $R/compare.json ;;
    controls) python3 controls_compare.py $R/controls.json ;;
    twophase) # the paper's file: worker format, exact single-phase derivatives
              for m in srk pr; do python3 twophase_exact.py $m $R/twophase_$m.json --paper > logs/twophase_$m.log 2>&1 & done; wait
              echo "  twophase: $(for m in srk pr; do tail -1 logs/twophase_$m.log; done | tr '\n' ' ')" ;;
    boundary) both twophase_boundary env TP_CASES=boundary python3 twophase_worker.py ;;
    exact)    both twophase_exact python3 twophase_exact.py ;;
    pureco2)  both pure_co2 python3 pure_co2_sw.py ;;
    jt)       both jt_eq3149 python3 jt_eq3149.py ;;
    infdil)   both infdil python3 infdil_gas.py ;;
    curves)   both curves python3 curve_worker.py ;;
    ch4iso)   for m in srk pr; do python3 ch4_iso.py compute $m > logs/ch4iso_$m.log 2>&1 & done; wait ;;
    yh2osalt) for m in srk pr; do python3 yh2o_salt.py compute $m > logs/yh2osalt_$m.log 2>&1 & done; wait ;;
    revcf)    for m in srk pr; do for j in tp_reference tp_ref_stable vl_branches; do python3 $j.py $m $R/${j}_$m.json > logs/${j}_$m.log 2>&1 & done; done; wait ;;
    revyw)    for m in srk pr; do python3 ch4_yw_analysis.py $m $R/yw_$m.json > logs/yw_$m.log 2>&1 & done; wait ;;
    phiscan)  for m in srk pr; do python3 phi_scan.py $m $R/phi_scan_$m.json > logs/phi_scan_$m.log 2>&1 & python3 phi_curve323.py $m $R/phi_curve323_$m.json > logs/phi_curve323_$m.log 2>&1 & done; wait ;;
    foldspread) python3 fold_spread.py $R/fold_spread.json ;;
    si)       python3 make_si_params.py ;;
    tables)   python3 make_tables.py ;;
    counts)   python3 gbb_counts.py > logs/gbb_counts.log 2>&1; python3 r28_counts.py > logs/r28_counts.log 2>&1 ;;
    revtab)   python3 tab_phi_parts.py ../tables; python3 born_radii_T.py ../figures ../tables ;;
    figs)     python3 fig_phi_CaCl2.py ../figures > logs/fig_phi_CaCl2.log 2>&1 || echo "  fig_phi_CaCl2 FAILED"
              python3 make_fig_kij_se.py ../figures > logs/make_fig_kij_se.log 2>&1 || echo "  make_fig_kij_se FAILED"
              for f in make_figs.py make_figs_twophase.py make_figs_boundary.py make_fig_pureco2.py make_fig_infdil.py kij_compare.py make_fig_yw.py fig_cf_reference.py; do python3 $f > logs/$f.log 2>&1 || echo "  $f FAILED"; done
              python3 ch4_iso.py plot > logs/ch4iso_plot.log 2>&1 || echo "  ch4_iso plot FAILED"
              python3 yh2o_salt.py plot > logs/yh2osalt_plot.log 2>&1 || echo "  yh2o_salt plot FAILED" ;;
    *) echo "unknown step $s"; exit 2 ;;
    esac
done
