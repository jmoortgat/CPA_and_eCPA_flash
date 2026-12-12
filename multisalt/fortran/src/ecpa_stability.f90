! ecpa_stability.f90 -- Michelsen TPD stability + combined driver
! (faithful port of ms_ecpa/stability.py: tpd_ssi, michelsen_tpd,
! make_k_init_from_trial, stability_flash, incl. the dew-point rescue).
module ecpa_stability
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ecpa_kinds, only: wp
  use ecpa_params, only: par_t
  use ecpa_newton, only: nan_wp, inf_wp, clip_np, maxabs_nan
  use ecpa_lnphi, only: lnphi_aq, lnphi_gas
  use ecpa_flash, only: flashopt_t, flashres_t, flash_kv, wilson_k, &
       dew_point_flash, SALINITY_AS_AQUEOUS, SALINITY_CHAIN
  implicit none
  private
  public :: tpdres_t, stabres_t, stabflash_t, tpd_ssi, michelsen_tpd, &
            make_k_init_from_trial, stability_flash

  integer, parameter :: SIDE_AQ = 1, SIDE_GAS = 2
  integer, parameter :: MAXTRIALS = 8
  ! Wide panel, run when no standard trial is informative: 7 per gas plus
  ! 3 for CH4+CO2 (mirrors _build_wide_trial_list).
  integer, parameter :: MAXWIDE = 17
  ! Every trial one call can run: standard + wide + the brine-reference
  ! test (gas trials of the standard panel only).
  integer, parameter :: MAXTRIALS_ALL = 2 * MAXTRIALS + MAXWIDE

  ! Evaluate aqueous stability trials on the flash's composition basis.
  ! See the note at the call site. Mirrors ms_ecpa/stability.py.
  logical, parameter :: AQ_TRIAL_ON_FLASH_BASIS = .true.

  ! A water-rich feed (z_H2O >= WATER_RICH_Z_H2O) found stable is tested
  ! again with the gas trials against the brine at the feed composition,
  ! when that brine has the lower Gibbs energy. See the note at
  ! BRINE_REFERENCE_FOR_WATER_RICH in ms_ecpa/stability.py, which this mirrors.
  ! Off by default since 1.2.0: stability_flash repeats the whole test with
  ! the aqueous reference instead (brine_ref, the liquid re-test below).
  logical, parameter :: BRINE_REFERENCE_FOR_WATER_RICH = .false.
  real(wp), parameter :: WATER_RICH_Z_H2O = 0.9_wp
  ! stabres_t%ref_side values
  integer, parameter :: REF_GAS = 0, REF_BRINE = 1

  type :: tpdres_t
     real(wp) :: tpd = 0.0_wp
     real(wp) :: W(3) = 0.0_wp
     real(wp) :: w_frac(3) = 0.0_wp
     real(wp) :: lnphi_trial(3) = 0.0_wp
     integer :: n_iter = 0
     logical :: converged = .false.
     integer :: side = 0
  end type tpdres_t

  type :: stabres_t
     logical :: stable = .true.
     real(wp) :: tpd_min = 0.0_wp
     integer :: ntrials = 0
     type(tpdres_t) :: trials(MAXTRIALS_ALL)
     integer :: best_idx = 0            ! 0 = none (Python -1)
     real(wp) :: d_ref(3) = 0.0_wp
     integer :: ierr = 0                ! 0 ok; 1 reference lnphi failed everywhere
     integer :: ref_side = REF_GAS      ! reference of the trial that gave tpd_min
     ! Converged trials that did not collapse to the feed. With best_idx = 0,
     ! n_informative = 0 is Python's "INCONCLUSIVE" stable.
     integer :: n_informative = 0
     logical :: escalated = .false.     ! the wide panel was run
  end type stabres_t

  type :: stabflash_t
     integer :: phases = 1
     real(wp) :: tpd_min = 0.0_wp
     logical :: stable = .true.
     logical :: has_flash = .false.
     type(flashres_t) :: flash
     ! route: 0 hard single-phase guard; 1 trial-K; 2 Wilson; 3 water-
     ! biased; 4 pure-SSI; 5 dual-trial; 6 dew rescue; 7 beta-degenerate
     ! single-phase; 8 soft fallback; 9 hard failure; -1 stability error
     integer :: route = 0
  end type stabflash_t

contains

  pure function safe_log(x) result(y)
    real(wp), intent(in) :: x
    real(wp) :: y
    y = log(max(x, 1.0e-300_wp))
  end function safe_log

  ! ------------------------------------------------------------------
  ! Reference vector of the brine at the feed composition, on the basis
  ! of the aqueous trials (mirrors _brine_reference). ok = .false. when
  ! the aqueous EoS has no root at the feed.
  ! ------------------------------------------------------------------
  subroutine brine_reference(par, z_ref, mi, T, P_Pa, d, ok)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: z_ref(3), mi(6), T, P_Pa
    real(wp), intent(out) :: d(3)
    logical, intent(out) :: ok
    real(wp) :: m_tot, x1w, s, x(3), lp(3), v3(3)
    integer :: nit, i

    d = 0.0_wp
    s = 1.0_wp
    if (AQ_TRIAL_ON_FLASH_BASIS) then
       m_tot = sum(mi)
       if (m_tot > 0.0_wp .and. z_ref(1) > 0.0_wp) then
          x1w = z_ref(1) / (1.0_wp + par%Mw * m_tot * z_ref(1))
          s = 1.0_wp - par%Mw * m_tot * x1w
       end if
    end if
    x = s * z_ref
    call lnphi_aq(par, x, mi, T, P_Pa, lp, v3, ok, nit)
    if (.not. ok) return
    if (.not. all(ieee_is_finite(lp))) then
       ok = .false.
       return
    end if
    do i = 1, 3
       d(i) = safe_log(x(i)) + lp(i)
    end do
  end subroutine brine_reference

  ! ------------------------------------------------------------------
  ! Single Michelsen TPD SSI trial in log space (mirrors tpd_ssi).
  ! ------------------------------------------------------------------
  subroutine tpd_ssi(par, d_i, trial_init, T, Pbar, mi, side, present, &
                     accelerated, tol, maxiter, res)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: d_i(3), trial_init(3), T, Pbar, mi(6)
    integer, intent(in) :: side
    logical, intent(in) :: present(3)
    logical, intent(in) :: accelerated
    real(wp), intent(in) :: tol
    integer, intent(in) :: maxiter
    type(tpdres_t), intent(out) :: res

    real(wp) :: W(3), P_Pa, sum_W, tpd, wn(3), sw
    real(wp) :: ln_s, s_tr, x1w_tr, m_tot_tr
    real(wp) :: lnphi_t(3), lnW(3), g_full(3), g(3), g_p(3), g_prev(3)
    real(wp) :: max_g, lnW_new(3), lnW_step(3), lnW_next(3), m_acc
    real(wp) :: v3(3), v2(2)
    integer :: it, i, n_p, nit
    logical :: converged, have_g_prev, ok
    real(wp) :: w_final(3), tpd_final

    W = trial_init
    do i = 1, 3
       if (present(i)) then
          W(i) = max(W(i), 1.0e-300_wp)
       else
          W(i) = 0.0_wp
       end if
    end do
    P_Pa = Pbar * 1.0e5_wp

    have_g_prev = .false.
    g_prev = 0.0_wp
    m_acc = 1.0_wp
    res%n_iter = 0
    converged = .false.
    lnphi_t = nan_wp()
    sum_W = sum(W)
    tpd = 1.0_wp - sum_W

    iter_loop: do it = 0, maxiter - 1
       sum_W = sum(W)
       if (.not. ieee_is_finite(sum_W) .or. sum_W <= 0.0_wp) exit iter_loop
       do i = 1, 3
          if (present(i)) then
             wn(i) = W(i) / sum_W
             wn(i) = max(wn(i), 1.0e-12_wp)
          else
             wn(i) = 0.0_wp
          end if
       end do
       sw = sum(wn)
       if (sw <= 0.0_wp) exit iter_loop
       wn = wn / sw

       ! Aqueous trials are evaluated on the composition basis the FLASH
       ! uses: x_aq = s*x with s the ion closure, so f_i = s x_i phi_i(s x) P
       ! and ln s enters g_i.  Passing the partition-basis wn with no ln s
       ! (the original convention) leaves the closure factor uncancelled,
       ! because the reference is built on the ion-free gas side.  Mirrors
       ! AQ_TRIAL_ON_FLASH_BASIS in ms_ecpa/stability.py.  Salt-free: s = 1.
       ln_s = 0.0_wp
       if (side == SIDE_AQ) then
          if (AQ_TRIAL_ON_FLASH_BASIS) then
             m_tot_tr = sum(mi)
             if (m_tot_tr > 0.0_wp .and. wn(1) > 0.0_wp) then
                x1w_tr = wn(1) / (1.0_wp + par%Mw * m_tot_tr * wn(1))
                s_tr = 1.0_wp - par%Mw * m_tot_tr * x1w_tr
                ln_s = log(s_tr)
                call lnphi_aq(par, s_tr * wn, mi, T, P_Pa, lnphi_t, v3, ok, nit)
             else
                call lnphi_aq(par, wn, mi, T, P_Pa, lnphi_t, v3, ok, nit)
             end if
          else
             call lnphi_aq(par, wn, mi, T, P_Pa, lnphi_t, v3, ok, nit)
          end if
       else
          call lnphi_gas(par, wn, T, P_Pa, -1.0_wp, 0.99_wp, lnphi_t, v2, ok)
       end if
       if (.not. ok) exit iter_loop
       lnphi_t = lnphi_t + ln_s

       do i = 1, 3
          if (present(i)) then
             lnW(i) = log(max(W(i), 1.0e-300_wp))
          else
             lnW(i) = 0.0_wp
          end if
       end do
       g_full = lnW + lnphi_t - d_i
       do i = 1, 3
          if (present(i)) then
             g(i) = g_full(i)
          else
             g(i) = 0.0_wp
          end if
       end do
       n_p = 0
       do i = 1, 3
          if (present(i)) then
             n_p = n_p + 1
             g_p(n_p) = g(i)
          end if
       end do
       max_g = maxabs_nan(g_p(1:n_p))

       lnW_new = d_i - lnphi_t
       do i = 1, 3
          if (present(i)) then
             lnW_step(i) = lnW_new(i) - lnW(i)
          else
             lnW_step(i) = 0.0_wp
          end if
       end do
       lnW_step = clip_np(lnW_step, -5.0_wp, 5.0_wp)

       if (accelerated .and. have_g_prev) then
          block
            real(wp) :: num_a, denom_a
            integer :: k_
            num_a = 0.0_wp
            denom_a = 0.0_wp
            do k_ = 1, n_p
               num_a = num_a + g_prev(k_) * g_prev(k_)
               denom_a = denom_a + g_prev(k_) * (g_prev(k_) - g_p(k_))
            end do
            if (abs(denom_a) > 1.0e-30_wp) then
               m_acc = abs(num_a / denom_a * m_acc)
               m_acc = min(max(m_acc, 1.0_wp), 10.0_wp)
            else
               m_acc = 1.0_wp
            end if
          end block
       end if
       g_prev(1:n_p) = g_p(1:n_p)
       have_g_prev = .true.

       lnW_next = lnW + m_acc * lnW_step
       lnW_next = clip_np(lnW_next, -500.0_wp, 500.0_wp)
       do i = 1, 3
          if (present(i)) then
             W(i) = exp(lnW_next(i))
          else
             W(i) = 0.0_wp
          end if
       end do

       sum_W = sum(W)
       if (ieee_is_finite(sum_W)) then
          tpd = 1.0_wp - sum_W
       else
          tpd = nan_wp()
       end if
       res%n_iter = it + 1

       if (max_g < tol) then
          converged = .true.
          exit iter_loop
       end if
    end do iter_loop

    if (all(ieee_is_finite(W))) then
       sum_W = sum(W)
    else
       sum_W = nan_wp()
    end if
    if (ieee_is_finite(sum_W)) then
       tpd_final = 1.0_wp - sum_W
    else
       tpd_final = nan_wp()
    end if
    if (ieee_is_finite(sum_W) .and. sum_W > 0.0_wp) then
       w_final = W / sum_W
    else
       w_final = 0.0_wp
    end if

    res%tpd = tpd_final
    res%W = W
    res%w_frac = w_final
    res%lnphi_trial = lnphi_t
    res%converged = converged
    res%side = side
  end subroutine tpd_ssi

  ! ------------------------------------------------------------------
  ! 8-trial schedule (mirrors _build_trial_list).
  ! ------------------------------------------------------------------
  subroutine build_trial_list(par, z, present, T, Pbar, w0s, sides, ntr)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: z(3), T, Pbar
    logical, intent(in) :: present(3)
    real(wp), intent(out) :: w0s(3, MAXTRIALS)
    integer, intent(out) :: sides(MAXTRIALS), ntr
    real(wp) :: K_wil(3), w(3), gas_share, z_gases(2), split(2), gas_total
    real(wp) :: w_aq_wil(3), w_gas_wil(3), s_aq, s_gas
    integer :: n_present_gas, i

    K_wil = wilson_k(par, T, Pbar)
    ntr = 0

    if (present(3)) then
       w = [0.01_wp, 0.0_wp, 0.99_wp]
       ntr = ntr + 1; w0s(:, ntr) = w; sides(ntr) = SIDE_GAS
       w = [0.10_wp, 0.0_wp, 0.90_wp]
       ntr = ntr + 1; w0s(:, ntr) = w; sides(ntr) = SIDE_GAS
    end if
    if (present(2)) then
       w = [0.01_wp, 0.99_wp, 0.0_wp]
       ntr = ntr + 1; w0s(:, ntr) = w; sides(ntr) = SIDE_GAS
       w = [0.10_wp, 0.90_wp, 0.0_wp]
       ntr = ntr + 1; w0s(:, ntr) = w; sides(ntr) = SIDE_GAS
    end if

    ! aq water-rich
    w = 0.0_wp
    w(1) = 0.99_wp
    n_present_gas = 0
    if (present(2)) n_present_gas = n_present_gas + 1
    if (present(3)) n_present_gas = n_present_gas + 1
    if (n_present_gas > 0) then
       gas_share = (1.0_wp - w(1)) / real(n_present_gas, wp)
       if (present(2)) w(2) = gas_share
       if (present(3)) w(3) = gas_share
    else
       w(1) = 1.0_wp
    end if
    ntr = ntr + 1; w0s(:, ntr) = w; sides(ntr) = SIDE_AQ

    ! aq moderate
    w = 0.0_wp
    if (n_present_gas == 2) then
       z_gases = [z(2), z(3)]
       if (sum(z_gases) > 0.0_wp) then
          split = z_gases / sum(z_gases)
       else
          split = [0.5_wp, 0.5_wp]
       end if
       gas_total = 0.10_wp
       w(2) = gas_total * split(1)
       w(3) = gas_total * split(2)
       w(1) = 1.0_wp - gas_total
    else if (n_present_gas == 1) then
       gas_total = 0.05_wp
       if (present(2)) w(2) = gas_total
       if (present(3)) w(3) = gas_total
       w(1) = 1.0_wp - gas_total
    else
       w(1) = 1.0_wp
    end if
    ntr = ntr + 1; w0s(:, ntr) = w; sides(ntr) = SIDE_AQ

    ! Wilson trials
    do i = 1, 3
       if (present(i)) then
          w_aq_wil(i) = z(i) / K_wil(i)
          w_gas_wil(i) = K_wil(i) * z(i)
       else
          w_aq_wil(i) = 0.0_wp
          w_gas_wil(i) = 0.0_wp
       end if
    end do
    s_aq = sum(w_aq_wil)
    s_gas = sum(w_gas_wil)
    if (s_aq > 0.0_wp) then
       ntr = ntr + 1; w0s(:, ntr) = w_aq_wil / s_aq; sides(ntr) = SIDE_AQ
    end if
    if (s_gas > 0.0_wp) then
       ntr = ntr + 1; w0s(:, ntr) = w_gas_wil / s_gas; sides(ntr) = SIDE_GAS
    end if
  end subroutine build_trial_list

  ! ------------------------------------------------------------------
  ! Wide panel across the composition range, for when every standard
  ! trial collapsed to the feed or failed (mirrors _build_wide_trial_list).
  ! ------------------------------------------------------------------
  subroutine build_wide_trial_list(present, w0s, sides, ntr)
    logical, intent(in) :: present(3)
    real(wp), intent(out) :: w0s(3, MAXWIDE)
    integer, intent(out) :: sides(MAXWIDE), ntr
    real(wp), parameter :: f_gas(7) = [0.10_wp, 0.25_wp, 0.40_wp, 0.55_wp, &
                                       0.70_wp, 0.85_wp, 0.95_wp]
    real(wp), parameter :: f_mix(3) = [0.30_wp, 0.60_wp, 0.90_wp]
    integer :: k, j

    ntr = 0
    if (.not. present(1)) return
    do k = 2, 3
       if (.not. present(k)) cycle
       do j = 1, 7
          ntr = ntr + 1
          w0s(:, ntr) = 0.0_wp
          w0s(k, ntr) = f_gas(j)
          w0s(1, ntr) = 1.0_wp - f_gas(j)
          sides(ntr) = merge(SIDE_GAS, SIDE_AQ, f_gas(j) >= 0.5_wp)
       end do
    end do
    if (present(2) .and. present(3)) then
       do j = 1, 3
          ntr = ntr + 1
          w0s(2, ntr) = 0.5_wp * f_mix(j)
          w0s(3, ntr) = 0.5_wp * f_mix(j)
          w0s(1, ntr) = 1.0_wp - f_mix(j)
          sides(ntr) = merge(SIDE_GAS, SIDE_AQ, f_mix(j) >= 0.5_wp)
       end do
    end if
  end subroutine build_wide_trial_list

  ! ------------------------------------------------------------------
  ! michelsen_tpd (mirrors the Python function; tpd_threshold is the
  ! POSITIVE classification threshold as in the Python signature).
  ! ------------------------------------------------------------------
  ! brine_ref (optional, default .false.): use the aqueous reference WITH
  ! the ions at the feed and skip the gas-side one (mirrors reference="brine").
  subroutine michelsen_tpd(par, z, mi, T, Pbar, tpd_threshold, res, brine_ref)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: z(3), mi(6), T, Pbar, tpd_threshold
    type(stabres_t), intent(out) :: res
    logical, intent(in), optional :: brine_ref

    logical, parameter :: accelerated = .true.
    real(wp), parameter :: tol = 1.0e-8_wp
    integer, parameter :: maxiter = 80
    real(wp), parameter :: early_tpd = -0.5_wp
    real(wp), parameter :: trivial_w_atol = 5.0e-3_wp

    logical :: present(3), got_ref, ok
    real(wp) :: P_Pa, z_ref(3), s, b_mix, B_mix_cap, Zh_B
    real(wp) :: Z_hints(7), lnphi_ref(3), v2(2), v3(3)
    real(wp) :: m_tot_ref, x1w_ref, sc_ref, x_aq_ref(3), x1w_brine
    real(wp) :: d_ref(3), w0s(3, MAXTRIALS)
    real(wp) :: d_brine(3), w0w(3, MAXWIDE)
    logical :: got_brine, ref_is_gas, stop_early
    integer :: sides(MAXTRIALS), ntr, sidesw(MAXWIDE), ntrw, i, i_t, nit
    real(wp) :: tpd_min, z_present(3)
    integer :: best_idx, best_before
    logical :: use_brine

    res = stabres_t()
    use_brine = .false.
    if (brine_flag_present(brine_ref)) use_brine = brine_ref
    present = (z > 0.0_wp)
    P_Pa = Pbar * 1.0e5_wp

    do i = 1, 3
       if (present(i)) then
          z_ref(i) = z(i)
       else
          z_ref(i) = 0.0_wp
       end if
    end do
    s = sum(z_ref)
    if (s <= 0.0_wp) then
       res%ierr = 1
       return
    end if
    z_ref = z_ref / s

    b_mix = par%b1 * z_ref(1) + par%b2 * z_ref(2) + par%b3 * z_ref(3)
    B_mix_cap = b_mix * P_Pa / par%R / T
    Zh_B = max(B_mix_cap * 1.2_wp + 0.3_wp, 1.0_wp)
    Z_hints = [1.0_wp, Zh_B, max(Zh_B * 1.3_wp, 2.0_wp), 0.7_wp, 0.5_wp, &
               max(B_mix_cap * 1.5_wp, 0.4_wp), 0.3_wp]
    got_ref = .false.
    do i = 1, 7
       if (use_brine) exit
       call lnphi_gas(par, z_ref, T, P_Pa, Z_hints(i), 0.99_wp, lnphi_ref, v2, ok)
       if (ok) then
          if (all(ieee_is_finite(lnphi_ref))) then
             got_ref = .true.
             exit
          end if
       end if
    end do
    ref_is_gas = got_ref
    if (.not. got_ref) then
       ! Aqueous-side reference fallback
       m_tot_ref = sum(mi)
       if (m_tot_ref > 0.0_wp) then
          x1w_ref = z_ref(1) / (1.0_wp + par%Mw * m_tot_ref * z_ref(1))
          sc_ref = 1.0_wp - par%Mw * m_tot_ref * x1w_ref
       else
          x1w_ref = z_ref(1)
          sc_ref = 1.0_wp
       end if
       x_aq_ref = [x1w_ref, z_ref(2) * sc_ref, z_ref(3) * sc_ref]
       call lnphi_aq(par, x_aq_ref, mi, T, P_Pa, lnphi_ref, v3, ok, nit)
       if (.not. ok) then
          if (m_tot_ref > 0.0_wp) then
             x1w_brine = 1.0_wp / (1.0_wp + par%Mw * m_tot_ref)
          else
             x1w_brine = 1.0_wp
          end if
          call lnphi_aq(par, [x1w_brine, 0.0_wp, 0.0_wp], mi, T, P_Pa, &
                        lnphi_ref, v3, ok, nit)
          if (.not. ok) then
             res%ierr = 1
             return
          end if
       end if
    end if

    do i = 1, 3
       d_ref(i) = safe_log(z_ref(i)) + lnphi_ref(i)
    end do
    do i = 1, 3
       if (.not. present(i)) d_ref(i) = 0.0_wp
    end do

    call build_trial_list(par, z, present, T, Pbar, w0s, sides, ntr)

    tpd_min = 0.0_wp
    best_idx = 0
    do i = 1, 3
       if (present(i)) then
          z_present(i) = z(i)
       else
          z_present(i) = 0.0_wp
       end if
    end do
    res%ntrials = 0
    res%n_informative = 0
    do i_t = 1, ntr
       call run_trial(d_ref, w0s(:, i_t), sides(i_t), stop_early)
       if (stop_early) exit
    end do

    ! A panel in which every trial collapsed to the trivial solution, or
    ! failed, has not established stability. Widen the search first.
    if (res%n_informative == 0) then
       call build_wide_trial_list(present, w0w, sidesw, ntrw)
       if (ntrw > 0) then
          res%escalated = .true.
          do i_t = 1, ntrw
             call run_trial(d_ref, w0w(:, i_t), sidesw(i_t), stop_early)
             if (stop_early) exit
          end do
       end if
    end if

    ! Water-rich feed reported stable: test it again against the brine at
    ! the feed composition, with the gas trials only. This can add a split
    ! the trials above missed; it cannot remove one they found.
    if (BRINE_REFERENCE_FOR_WATER_RICH .and. ref_is_gas .and. &
        z_ref(1) >= WATER_RICH_Z_H2O .and. &
        (best_idx <= 0 .or. tpd_min > -tpd_threshold)) then
       call brine_reference(par, z_ref, mi, T, P_Pa, d_brine, got_brine)
       if (got_brine) then
          do i = 1, 3
             if (.not. present(i)) d_brine(i) = 0.0_wp
          end do
          if (sum(z_ref * d_brine) < sum(z_ref * d_ref)) then
             best_before = best_idx
             do i_t = 1, ntr
                if (sides(i_t) /= SIDE_GAS) cycle
                call run_trial(d_brine, w0s(:, i_t), sides(i_t), stop_early)
                if (stop_early) exit
             end do
             if (best_idx /= best_before) res%ref_side = REF_BRINE
          end if
       end if
    end if

    if (best_idx <= 0) then
       res%stable = .true.
    else
       res%stable = (tpd_min > -tpd_threshold)
    end if
    res%tpd_min = tpd_min
    res%best_idx = best_idx
    res%d_ref = d_ref

  contains

    ! One trial against reference d: store it, and update tpd_min,
    ! best_idx and n_informative (mirrors _run_panel). stop = .true. when
    ! the trial gives tpd < early_tpd, which ends the current panel.
    subroutine run_trial(d, w_init, side, stop)
      real(wp), intent(in) :: d(3), w_init(3)
      integer, intent(in) :: side
      logical, intent(out) :: stop
      real(wp) :: W0(3)
      type(tpdres_t) :: tr
      logical :: trivial
      integer :: j

      stop = .false.
      do j = 1, 3
         if (present(j)) then
            W0(j) = max(w_init(j), 1.0e-12_wp)
         else
            W0(j) = 0.0_wp
         end if
      end do
      call tpd_ssi(par, d, W0, T, Pbar, mi, side, present, &
                   accelerated, tol, maxiter, tr)
      res%ntrials = res%ntrials + 1
      res%trials(res%ntrials) = tr
      trivial = (maxabs_nan(tr%w_frac - z_present) < trivial_w_atol)
      ! A trial that did not converge has not found a stationary point:
      ! its tpd is wherever the SSI loop happened to stop -- maxiter
      ! exhaustion, a non-finite or non-positive sum_W, or a failed
      ! lnphi_aq/lnphi_gas -- evaluated on a partially-updated W.  Such a
      ! trial must not set tpd_min, nor become best_idx and so supply the
      ! w_frac that seeds make_k_init_from_trial and the FIXED aqueous
      ! composition of the dew-point rescue, nor count as informative.
      ! Mirrors the same guard in ms_ecpa/stability.py::michelsen_tpd; the
      ! dual-trial block in stability_flash below already requires
      ! tr%converged.
      if (.not. tr%converged) return
      if (trivial .or. .not. ieee_is_finite(tr%tpd)) return
      res%n_informative = res%n_informative + 1
      if (tr%tpd < tpd_min) then
         tpd_min = tr%tpd
         best_idx = res%ntrials
      end if
      stop = (tr%tpd < early_tpd)
    end subroutine run_trial

  end subroutine michelsen_tpd

  ! ------------------------------------------------------------------
  ! K init from best trial (mirrors make_k_init_from_trial).
  ! ------------------------------------------------------------------
  function make_k_init_from_trial(par, tr, z, T, Pbar) result(K)
    type(par_t), intent(in) :: par
    type(tpdres_t), intent(in) :: tr
    real(wp), intent(in) :: z(3), T, Pbar
    real(wp) :: K(3)
    logical :: present(3)
    real(wp) :: K_wil(3), num, denom
    real(wp), parameter :: eps = 1.0e-12_wp
    integer :: i

    present = (z > 0.0_wp)
    K_wil = wilson_k(par, T, Pbar)
    do i = 1, 3
       if (present(i)) then
          K(i) = K_wil(i)
       else
          K(i) = nan_wp()
       end if
    end do
    do i = 1, 3
       if (.not. present(i)) cycle
       if (tr%side == SIDE_GAS) then
          denom = max(z(i), eps)
          num = max(tr%w_frac(i), eps)
          K(i) = num / denom
       else
          num = max(z(i), eps)
          denom = max(tr%w_frac(i), eps)
          K(i) = num / denom
       end if
    end do
    do i = 1, 3
       if (present(i)) then
          K(i) = clip_np(K(i), 1.0e-6_wp, 1.0e6_wp)
       else
          K(i) = nan_wp()
       end if
    end do
    if (present(1) .and. ieee_is_finite(K(1))) then
       if (K(1) > 2.0_wp) K(1) = K_wil(1)
    end if
  end function make_k_init_from_trial

  ! ------------------------------------------------------------------
  ! Split / phase-swap classifiers (mirror _is_real_split /
  ! _is_phase_swapped).
  ! ------------------------------------------------------------------
  logical function is_real_split(fr)
    type(flashres_t), intent(in) :: fr
    real(wp), parameter :: eps_beta = 1.0e-4_wp
    is_real_split = .false.
    if (.not. fr%converged) return
    if (.not. ieee_is_finite(fr%beta)) return
    is_real_split = (fr%beta > eps_beta .and. fr%beta < 1.0_wp - eps_beta)
  end function is_real_split

  ! Vapour pressure of pure water [bar], Wagner & Pruss (IAPWS 1992)
  ! auxiliary equation; huge() above the critical temperature.
  real(wp) function psat_water_bar(T)
    real(wp), intent(in) :: T
    real(wp), parameter :: Tc = 647.096_wp, pc = 220.64_wp
    real(wp) :: tau, s
    if (T >= Tc) then
       psat_water_bar = huge(1.0_wp)
       return
    end if
    tau = 1.0_wp - T / Tc
    s = -7.85951783_wp * tau + 1.84408259_wp * tau**1.5_wp &
        - 11.7866497_wp * tau**3 + 22.6807411_wp * tau**3.5_wp &
        - 15.9618719_wp * tau**4 + 1.80122502_wp * tau**7.5_wp
    psat_water_bar = pc * exp(Tc / T * s)
  end function psat_water_bar

  ! present() is shadowed by a local array inside michelsen_tpd.
  logical function brine_flag_present(flag)
    logical, intent(in), optional :: flag
    brine_flag_present = present(flag)
  end function brine_flag_present

  ! Mirrors _is_small_split: converged, eps_small < beta <= eps_beta (or the
  ! mirror near 1), some |K - 1| > k_tol, phases in their places.
  logical function is_small_split(fr)
    type(flashres_t), intent(in) :: fr
    real(wp), parameter :: eps_small = 1.0e-10_wp, eps_beta = 1.0e-4_wp
    real(wp), parameter :: k_tol = 1.0e-3_wp
    real(wp) :: b, dk
    integer :: i
    logical :: any_m
    is_small_split = .false.
    if (.not. fr%converged) return
    b = fr%beta
    if (.not. ieee_is_finite(b)) return
    if (.not. ((b > eps_small .and. b <= eps_beta) .or. &
               (b >= 1.0_wp - eps_beta .and. b < 1.0_wp - eps_small))) return
    dk = 0.0_wp
    any_m = .false.
    do i = 1, 3
       if (fr%x_aq(i) > 0.0_wp .and. fr%y_gas(i) > 0.0_wp) then
          any_m = .true.
          dk = max(dk, abs(fr%y_gas(i) / fr%x_aq(i) - 1.0_wp))
       end if
    end do
    if (.not. any_m .or. dk <= k_tol) return
    is_small_split = .not. is_phase_swapped(fr)
  end function is_small_split

  logical function is_phase_swapped(fr)
    type(flashres_t), intent(in) :: fr
    real(wp) :: x_w_aq, y_w_gas
    is_phase_swapped = .false.
    if (.not. fr%converged) return
    x_w_aq = fr%x_aq(1)
    y_w_gas = fr%y_gas(1)
    if (.not. (ieee_is_finite(x_w_aq) .and. ieee_is_finite(y_w_gas))) return
    if (y_w_gas > 0.5_wp .and. y_w_gas > 2.0_wp * x_w_aq) then
       is_phase_swapped = .true.
       return
    end if
    if (ieee_is_finite(fr%Z_aq) .and. ieee_is_finite(fr%Z_gas)) then
       if (fr%Z_aq > fr%Z_gas + 0.1_wp) then
          is_phase_swapped = .true.
          return
       end if
    end if
    if (ieee_is_finite(fr%chi_aq)) then
       if (x_w_aq > 0.1_wp .and. fr%chi_aq > 0.8_wp) then
          is_phase_swapped = .true.
          return
       end if
    end if
  end function is_phase_swapped

  ! ------------------------------------------------------------------
  ! Combined stability + flash driver (mirrors stability_flash).
  ! warm (optional, caller-owned): previous-step state; when valid it
  ! adds a leading warm flash attempt and seeds the inner solves --
  ! cold calls are bit-identical to the Python reference.
  ! ------------------------------------------------------------------
  ! salinity_convention is OPTIONAL and defaults to "as-aqueous"
  ! (SALINITY_AS_AQUEOUS), matching the Python default.  It is threaded
  ! into every flash_kv attempt and into the dew-point rescue, exactly
  ! as Python forwards it through **flash_kwargs.  The Michelsen TPD
  ! stage does NOT see it -- neither does the reference implementation.
  subroutine stability_flash(par, T, Pbar, z, mi, sf, stab_out, warm_opt, &
                             salinity_convention)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T, Pbar, z(3), mi(6)
    type(stabflash_t), intent(out) :: sf
    type(stabres_t), intent(out) :: stab_out
    type(flashopt_t), intent(in), optional :: warm_opt
    integer, intent(in), optional :: salinity_convention
    integer :: sconv

    real(wp), parameter :: tpd_threshold = -0.005_wp
    real(wp), parameter :: tpd_soft_threshold = -0.1_wp

    type(stabres_t) :: stab, stab_b
    type(flashres_t) :: fr, last_fr, last_degenerate_fr
    logical :: have_last_fr, have_last_degen
    type(flashopt_t) :: opt
    real(wp) :: K_trial(3), K_wb(3), K_dual(3), x_aq_TPD(3)
    integer :: i, ig, ia
    logical :: found_dual, dew_ok
    real(wp) :: tg, ta
    real(wp), parameter :: eps = 1.0e-12_wp

    sf = stabflash_t()
    sconv = SALINITY_AS_AQUEOUS
    if (present(salinity_convention)) sconv = salinity_convention

    ! Optional simulator warm-start attempt (extension; OFF for golden
    ! verification -- see module header).
    if (present(warm_opt)) then
       if (warm_opt%have_kinit) then
          call flash_kv(par, T, Pbar, z, mi, warm_opt, fr)
          if (is_real_split(fr)) then
             if (.not. is_phase_swapped(fr)) then
                call michelsen_tpd(par, z, mi, T, Pbar, -tpd_threshold, stab)
                ! The warm K-vector is a guess carried over from another
                ! state, so its split is only accepted when the TPD test
                ! agrees the feed is unstable -- otherwise a held-over
                ! K-vector can give Rachford-Rice a split inside the
                ! weakly-negative band that tpd_threshold exists to absorb,
                ! and the same state would come back single-phase on a cold
                ! call.  ierr /= 0 means no reference lnphi was obtained, so
                ! stab%tpd_min is the type default (0.0) and not a measured
                ! tangent-plane distance; it must not be published as one.
                ! Both cases fall through to the cold path below, which
                ! recomputes the test and reports route 0 or route -1.
                if (stab%ierr == 0 .and. stab%tpd_min <= tpd_threshold) then
                   stab_out = stab
                   sf%phases = 2
                   sf%tpd_min = stab%tpd_min
                   sf%stable = .false.
                   sf%has_flash = .true.
                   sf%flash = fr
                   sf%route = 10
                   return
                end if
             end if
          end if
       end if
    end if

    call michelsen_tpd(par, z, mi, T, Pbar, -tpd_threshold, stab)
    stab_out = stab
    if (stab%ierr /= 0) then
       sf%route = -1
       sf%phases = 1
       sf%stable = .true.
       sf%tpd_min = nan_wp()
       return
    end if

    sf%tpd_min = stab%tpd_min

    ! Liquid re-test (2026-10-04): the reference above is the ion-free gas
    ! EoS, which can take a vapour-like root of a water-rich feed and ignores
    ! the ions, so gas-poor feeds just above their bubble point (brines, and
    ! salt-free water, e.g. 0.2 % CH4 at 423 K and 10-27 bar) come out
    ! stable.  Only when that test says stable, for a gas-poor feed above the
    ! vapour pressure of water (where the liquid exists), repeat it with the
    ! liquid (aqueous, with the ions) reference and continue with it if it
    ! finds the feed unstable (mirrors the Python condition).
    if (stab%tpd_min > tpd_threshold .and. &
        z(1) >= 0.9_wp .and. Pbar > psat_water_bar(T)) then
       call michelsen_tpd(par, z, mi, T, Pbar, -tpd_threshold, stab_b, &
                          brine_ref=.true.)
       if (stab_b%ierr == 0 .and. stab_b%tpd_min <= tpd_threshold) then
          stab = stab_b
          stab_out = stab
          sf%tpd_min = stab%tpd_min
       end if
    end if

    ! Hard guard
    if (stab%tpd_min > tpd_threshold) then
       sf%phases = 1
       sf%stable = .true.
       sf%route = 0
       return
    end if

    have_last_fr = .false.
    have_last_degen = .false.

    ! -- Attempt 1: K_init from best trial ---------------------------
    if (stab%best_idx > 0) then
       K_trial = make_k_init_from_trial(par, stab%trials(stab%best_idx), z, T, Pbar)
       opt = flashopt_t()
       opt%salinity_convention = sconv
       opt%have_kinit = .true.
       opt%K_init = K_trial
       call flash_kv(par, T, Pbar, z, mi, opt, fr)
       if (is_real_split(fr)) then
          if (.not. is_phase_swapped(fr)) then
             call finish_two_phase(fr, 1)
             return
          end if
       end if
       if (fr%converged) then
          last_degenerate_fr = fr
          have_last_degen = .true.
       end if
    end if

    ! -- Attempt 2: Wilson K_init ------------------------------------
    opt = flashopt_t()
    opt%salinity_convention = sconv
    opt%have_kinit = .true.
    opt%K_init = wilson_k(par, T, Pbar)
    call flash_kv(par, T, Pbar, z, mi, opt, fr)
    if (is_real_split(fr)) then
       if (.not. is_phase_swapped(fr)) then
          call finish_two_phase(fr, 2)
          return
       end if
    end if
    if (fr%converged) then
       last_degenerate_fr = fr
       have_last_degen = .true.
    end if
    last_fr = fr
    have_last_fr = .true.

    ! -- Attempt 3: water-biased K -----------------------------------
    K_wb = wilson_k(par, T, Pbar)
    do i = 1, 3
       if (.not. (z(i) > 0.0_wp)) K_wb(i) = nan_wp()
    end do
    if (z(1) > 0.0_wp) K_wb(1) = min(K_wb(1), 1.0e-3_wp)
    do i = 2, 3
       if (z(i) > 0.0_wp) K_wb(i) = max(K_wb(i), 5.0_wp)
    end do
    opt = flashopt_t()
    opt%salinity_convention = sconv
    opt%have_kinit = .true.
    opt%K_init = K_wb
    call flash_kv(par, T, Pbar, z, mi, opt, fr)
    if (is_real_split(fr)) then
       if (.not. is_phase_swapped(fr)) then
          call finish_two_phase(fr, 3)
          return
       end if
    end if
    if (fr%converged) then
       last_degenerate_fr = fr
       have_last_degen = .true.
    end if
    if (.not. have_last_fr) then
       last_fr = fr
       have_last_fr = .true.
    else if (fr%n_iter_ssi > last_fr%n_iter_ssi) then
       last_fr = fr
    end if

    ! -- Attempt 4: pure SSI -----------------------------------------
    opt = flashopt_t()
    opt%salinity_convention = sconv
    opt%have_kinit = .true.
    opt%K_init = wilson_k(par, T, Pbar)
    opt%accelerated = .false.
    opt%use_newton = .false.
    opt%maxiter = 200
    call flash_kv(par, T, Pbar, z, mi, opt, fr)
    if (is_real_split(fr)) then
       if (.not. is_phase_swapped(fr)) then
          call finish_two_phase(fr, 4)
          return
       end if
    end if
    if (fr%converged) then
       last_degenerate_fr = fr
       have_last_degen = .true.
    end if
    if (.not. have_last_fr) then
       last_fr = fr
       have_last_fr = .true.
    else if (fr%n_iter_ssi > last_fr%n_iter_ssi) then
       last_fr = fr
    end if

    ! -- Attempt 4b: dual-trial K-init -------------------------------
    ig = 0; ia = 0
    tg = 0.0_wp; ta = 0.0_wp
    do i = 1, stab%ntrials
       associate (tr => stab%trials(i))
         if (.not. (tr%converged .and. ieee_is_finite(tr%tpd) .and. &
                    tr%tpd < 0.0_wp)) cycle
         if (tr%side == SIDE_GAS) then
            if (ig == 0 .or. tr%tpd < tg) then
               ig = i; tg = tr%tpd
            end if
         end if
         if (tr%side == SIDE_AQ) then
            if (ia == 0 .or. tr%tpd < ta) then
               ia = i; ta = tr%tpd
            end if
         end if
       end associate
    end do
    found_dual = (ig > 0 .and. ia > 0)
    if (found_dual) then
       do i = 1, 3
          if (z(i) > 0.0_wp) then
             K_dual(i) = max(stab%trials(ig)%w_frac(i), eps) &
                         / max(stab%trials(ia)%w_frac(i), eps)
             K_dual(i) = min(max(K_dual(i), 1.0e-6_wp), 1.0e6_wp)
          else
             K_dual(i) = nan_wp()
          end if
       end do
       opt = flashopt_t()
       opt%salinity_convention = sconv
       opt%have_kinit = .true.
       opt%K_init = K_dual
       call flash_kv(par, T, Pbar, z, mi, opt, fr)
       if (is_real_split(fr)) then
          if (.not. is_phase_swapped(fr)) then
             call finish_two_phase(fr, 5)
             return
          end if
       end if
       if (fr%converged) then
          last_degenerate_fr = fr
          have_last_degen = .true.
       end if
    end if

    ! -- Attempt 5: dew-point rescue ---------------------------------
    if (stab%tpd_min < -1.0e-3_wp .and. stab%best_idx > 0) then
       associate (bt => stab%trials(stab%best_idx))
         if (bt%side == SIDE_AQ .and. bt%w_frac(1) > 0.5_wp) then
            x_aq_TPD = bt%w_frac / sum(bt%w_frac)
            call dew_point_flash(par, T, Pbar, z, mi, x_aq_TPD, fr, dew_ok, &
                                 salinity_convention=sconv)
            if (dew_ok) then
               if (is_real_split(fr)) then
                  call finish_two_phase(fr, 6)
                  return
               end if
            end if
         end if
       end associate
    end if

    ! -- small split (2026-10-04) -------------------------------------
    ! A converged split with beta below eps_beta of is_real_split is still a
    ! split when the feed is unstable and the phases differ (gas-poor feeds
    ! just above their bubble point have beta of 1e-5 to 1e-3).
    if (have_last_degen) then
       if (is_small_split(last_degenerate_fr)) then
          call finish_two_phase(last_degenerate_fr, 11)
          return
       end if
    end if

    ! -- beta-degenerate fallback ------------------------------------
    if (have_last_degen) then
       sf%phases = 1
       sf%stable = .true.
       sf%has_flash = .true.
       sf%flash = last_degenerate_fr
       sf%route = 7
       return
    end if

    ! -- soft fallback -----------------------------------------------
    if (stab%tpd_min > tpd_soft_threshold) then
       sf%phases = 1
       sf%stable = .true.
       sf%route = 8
       return
    end if

    ! -- hard failure ------------------------------------------------
    sf%phases = 2
    sf%stable = .false.
    if (have_last_fr) then
       sf%has_flash = .true.
       sf%flash = last_fr
    end if
    sf%route = 9

  contains

    subroutine finish_two_phase(fres, route)
      type(flashres_t), intent(in) :: fres
      integer, intent(in) :: route
      sf%phases = 2
      sf%tpd_min = stab%tpd_min
      sf%stable = .false.
      sf%has_flash = .true.
      sf%flash = fres
      sf%route = route
    end subroutine finish_two_phase

  end subroutine stability_flash

end module ecpa_stability
