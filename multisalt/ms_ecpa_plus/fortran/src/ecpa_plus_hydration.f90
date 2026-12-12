! ecpa_plus_hydration.f90 -- ms-eCPA+ ion-hydration physics.
!
! Compiled together with the ms-eCPA Fortran core (its Makefile EXT_SRCS
! hook) into libecpa_plus; installs itself through the core's generic
! extension points (ecpa_extensions, ecpa_params::ext_param_lookup).
!
! Kernel route: a transcription of the inline hydration code that the
! core carried until ms-eCPA v-baseline-pre-hooks (ecpa_lnphi.f90 and
! ecpa_hydration.f90 there), operation for operation, so the result is
! the same bits. Mirrors ms_ecpa_plus/hydration.py.
! Colligative route: the Paper IV fitting harness (cofit_model +
! variant_model + trend_model UNIFORM), mirroring
! ms_ecpa_plus/colligative.py.
!
! Parameters live in par%ext:
!   1 HYDRATION_EPSR  2 HYDRATION_HELMHOLTZ  3 EPSR_PENELOUX_DIPOLE
!   4 HYDRATION_VPEN  5 HYDRATION_VANTHOFF   6 Ehyd_R   7 S_hyd
!   8-13 Nhyd (Na Cl K Ca Mg SO4)
! par%ext is 0 on context creation: the caller sets S_hyd = 1 and Nhyd
! (ms_ecpa_plus.fortran.PlusEngine does) before relying on defaults.
module ecpa_plus_hydration
  use, intrinsic :: iso_c_binding, only: c_int
  use ecpa_kinds, only: wp
  use ecpa_params, only: par_t, ext_param_lookup, pen_t
  use ecpa_extensions, only: aq_terms_t, aq_terms_hook, aq_seeds_hook, &
                             coll_dielectric_hook, coll_helmholtz_hook, &
                             assoc_scheme_t, assoc_scheme_hook
  use ecpa_water, only: rho_w_sat
  implicit none
  private
  public :: ecpa_plus_install, ecpa_plus_uninstall

  integer, parameter :: I_EPSR = 1, I_HELM = 2, I_PEN = 3, I_VPEN = 4, &
                        I_VANT = 5, I_EHYD = 6, I_SHYD = 7, I_NHYD = 8, &
                        I_CO2X_MODE = 14, I_CO2X_B = 15, I_CO2X_EPS = 18
  real(wp), parameter :: T_REF_COLL = 298.15_wp

contains

  ! ---------------------------------------------------------------- setup
  subroutine ecpa_plus_install() bind(c, name='ecpa_plus_install')
    ext_param_lookup => plus_lookup
    aq_terms_hook => plus_aq_terms
    aq_seeds_hook => plus_aq_seeds
    coll_dielectric_hook => plus_coll_dielectric
    coll_helmholtz_hook => plus_coll_helmholtz
    assoc_scheme_hook => plus_assoc_scheme
  end subroutine ecpa_plus_install

  subroutine ecpa_plus_uninstall() bind(c, name='ecpa_plus_uninstall')
    ext_param_lookup => null()
    aq_terms_hook => null()
    aq_seeds_hook => null()
    coll_dielectric_hook => null()
    coll_helmholtz_hook => null()
    assoc_scheme_hook => null()
  end subroutine ecpa_plus_uninstall

  subroutine plus_lookup(name, slot, nlen)
    character(len=*), intent(in) :: name
    integer, intent(out) :: slot, nlen
    nlen = 1
    select case (name)
    case ('HYDRATION_EPSR');       slot = I_EPSR
    case ('HYDRATION_HELMHOLTZ');  slot = I_HELM
    case ('EPSR_PENELOUX_DIPOLE'); slot = I_PEN
    case ('HYDRATION_VPEN');       slot = I_VPEN
    case ('HYDRATION_VANTHOFF');   slot = I_VANT
    case ('Ehyd_R');               slot = I_EHYD
    case ('S_hyd');                slot = I_SHYD
    case ('Nhyd');                 slot = I_NHYD; nlen = 6
    case ('CO2X_MODE');            slot = I_CO2X_MODE
    case ('CO2X_B');               slot = I_CO2X_B; nlen = 3
    case ('CO2X_EPS');             slot = I_CO2X_EPS
    case default;                  slot = -1; nlen = 0
    end select
  end subroutine plus_lookup

  pure logical function on(par, i)
    type(par_t), intent(in) :: par
    integer, intent(in) :: i
    on = par%ext(i) /= 0.0_wp
  end function on

  ! ------------------------------------ CO2-water association scheme
  ! Mirrors ms_ecpa_plus.hydration.co2_scheme. Slots 14 CO2X_MODE,
  ! 15-17 CO2X_B (beta quadratic in T/Tc3), 18 CO2X_EPS [K].
  subroutine plus_assoc_scheme(par, T, active, sch)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T
    logical, intent(out) :: active
    type(assoc_scheme_t), intent(out) :: sch
    integer :: mode
    real(wp) :: tau, full, beta, f, nA
    mode = nint(par%ext(I_CO2X_MODE))
    active = mode /= 0
    if (.not. active) return
    tau = T / par%Tc3
    full = exp(par%epsW / T) - 1.0_wp
    if (mode == 1 .or. mode == 2) then
       beta = par%ext(I_CO2X_B) * tau**2 + par%ext(I_CO2X_B + 1) * tau &
              + par%ext(I_CO2X_B + 2)
       f = beta * (exp(0.5_wp * par%epsW / T) - 1.0_wp) / full
       nA = merge(1.0_wp, 2.0_wp, mode == 1)
    else
       f = par%ext(I_CO2X_B + 2) * (exp(par%ext(I_CO2X_EPS) / T) - 1.0_wp) / full
       nA = 1.0_wp
    end if
    sch%nA = [2.0_wp, nA]; sch%nD = [2.0_wp, 0.0_wp]
    sch%fA = [par%S12A, f]; sch%fD = [par%S12A, 0.0_wp]
  end subroutine plus_assoc_scheme

  ! ---------------------------------------------------- kernel physics
  pure function delta_wj(par, T) result(d)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T
    real(wp) :: d
    if (on(par, I_VANT)) then
       d = par%ext(I_SHYD) * (1.0_wp / rho_w_sat(par%Tref)) &
           * exp(par%ext(I_EHYD) * (1.0_wp / T - 1.0_wp / par%Tref))
    else
       d = par%ext(I_SHYD) / rho_w_sat(T)
    end if
  end function delta_wj

  pure subroutine theta_w_state(par, rho, x1w, xiw, T, Theta, W, S, D)
    type(par_t), intent(in) :: par
    complex(wp), intent(in) :: rho
    real(wp), intent(in) :: x1w, xiw(6), T
    complex(wp), intent(out) :: Theta, W, S, D
    real(wp) :: Delta
    complex(wp) :: q
    Delta = delta_wj(par, T)
    W = Delta * rho * x1w
    S = Delta * rho * sum(xiw * 2.0_wp * par%ext(I_NHYD:I_NHYD + 5))
    q = 1.0_wp + S - W
    Theta = (-q + sqrt(q * q + 4.0_wp * W)) / (2.0_wp * W)
    D = 2.0_wp * W * Theta + q
  end subroutine theta_w_state

  pure subroutine aion_contributions(par, Theta, W, x1w, xiw, Zion, lnPHIw_ion)
    type(par_t), intent(in) :: par
    complex(wp), intent(in) :: Theta, W
    real(wp), intent(in) :: x1w, xiw(6)
    complex(wp), intent(out) :: Zion, lnPHIw_ion
    complex(wp) :: Theta_j
    Theta_j = 1.0_wp / (1.0_wp + W * Theta)
    Zion = -0.5_wp * (x1w * (1.0_wp - Theta) &
           + sum(xiw * 2.0_wp * par%ext(I_NHYD:I_NHYD + 5) * (1.0_wp - Theta_j)))
    lnPHIw_ion = log(Theta)
  end subroutine aion_contributions

  pure subroutine theta_w_derivs(Theta, W, S, D, Delta_rho, VdThdV, NdThdN1)
    complex(wp), intent(in) :: Theta, W, S, D, Delta_rho
    complex(wp), intent(out) :: VdThdV, NdThdN1
    VdThdV = Theta * (S - W * (1.0_wp - Theta)) / D
    NdThdN1 = Theta * (1.0_wp - Theta) * Delta_rho / D
  end subroutine theta_w_derivs

  subroutine plus_aq_terms(par, T, rho, x1w, x2w, x3w, xiw, active, terms)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T, x1w, x2w, x3w, xiw(6)
    complex(wp), intent(in) :: rho
    logical, intent(out) :: active
    type(aq_terms_t), intent(out) :: terms
    real(wp) :: Pen_i(6), Pen_i_h(6)
    complex(wp) :: r_pen, r_hyd, Thw, ThWq, ThSq, ThDq, Zion, lnPHI1ion
    complex(wp) :: Tw, Ww, Ss, Dd, VdThdV, NdThdN1
    logical :: hyd_any
    active = on(par, I_EPSR) .or. on(par, I_HELM) .or. on(par, I_PEN)
    terms = aq_terms_t()
    if (.not. active) return
    if (on(par, I_PEN)) then
       Pen_i = pen_t(par, T)
       r_pen = 1.0_wp / (1.0_wp + rho * sum(xiw * Pen_i))
    else
       r_pen = (1.0_wp, 0.0_wp)
    end if
    hyd_any = on(par, I_EPSR) .or. on(par, I_HELM)
    if (on(par, I_VPEN) .and. hyd_any) then
       if (on(par, I_PEN)) then
          r_hyd = r_pen
       else
          Pen_i_h = pen_t(par, T)
          r_hyd = 1.0_wp / (1.0_wp + rho * sum(xiw * Pen_i_h))
       end if
    else
       r_hyd = (1.0_wp, 0.0_wp)
    end if
    Thw = (1.0_wp, 0.0_wp); ThWq = (0.0_wp, 0.0_wp)
    ThSq = (0.0_wp, 0.0_wp); ThDq = (1.0_wp, 0.0_wp)
    Zion = (0.0_wp, 0.0_wp); lnPHI1ion = (0.0_wp, 0.0_wp)
    if (hyd_any) then
       call theta_w_state(par, rho * r_hyd, x1w, xiw, T, Tw, Ww, Ss, Dd)
       if (on(par, I_EPSR)) then
          Thw = Tw; ThWq = Ww; ThSq = Ss; ThDq = Dd
       end if
       if (on(par, I_HELM)) then
          call aion_contributions(par, Tw, Ww, x1w, xiw, Zion, lnPHI1ion)
          Zion = r_hyd * Zion
       end if
    end if
    call theta_w_derivs(Thw, ThWq, ThSq, ThDq, ThWq / x1w, VdThdV, NdThdN1)
    terms%r_d = r_pen
    terms%w = Thw
    terms%VdwdV = r_hyd * VdThdV
    terms%NdwdN1 = NdThdN1
    terms%Z = Zion
    terms%lnphi = [lnPHI1ion, (0.0_wp, 0.0_wp), (0.0_wp, 0.0_wp)]
  end subroutine plus_aq_terms

  subroutine plus_aq_seeds(par, Zw_liq, nextra, seeds)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: Zw_liq
    integer, intent(out) :: nextra
    real(wp), intent(out) :: seeds(3, 8)
    seeds = 0.0_wp
    nextra = 0
    if (on(par, I_HELM)) then
       seeds(:, 1) = [1.67_wp * Zw_liq, 39.0_wp, 0.097_wp]
       seeds(:, 2) = [1.9_wp * Zw_liq, 36.0_wp, 0.10_wp]
       nextra = 2
    end if
  end subroutine plus_aq_seeds

  ! ------------------------------------------------- colligative route
  pure function delta_coll(par, T) result(d)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T
    real(wp) :: d
    if (on(par, I_VANT)) then
       d = (1.0_wp / rho_w_sat(T_REF_COLL)) &
           * exp(par%ext(I_EHYD) * (1.0_wp / T - 1.0_wp / T_REF_COLL))
    else
       d = 1.0_wp / rho_w_sat(T)
    end if
  end function delta_coll

  pure subroutine theta_coll(par, cw, cions, Delta, Th, Th_j)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: cw, cions(6), Delta
    real(wp), intent(out) :: Th, Th_j
    real(wp) :: d, W, S, q
    d = par%ext(I_SHYD) * Delta
    W = d * cw
    S = d * sum(cions * 2.0_wp * par%ext(I_NHYD:I_NHYD + 5))
    q = 1.0_wp + S - W
    Th = (-q + sqrt(q * q + 4.0_wp * W)) / (2.0_wp * W)
    Th_j = 1.0_wp / (1.0_wp + W * Th)
  end subroutine theta_coll

  subroutine plus_coll_dielectric(par, n, V, T, r_d, w)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: n(7), V, T
    real(wp), intent(out) :: r_d, w
    real(wp) :: Pen_i(6), ch(7), Thj
    r_d = 1.0_wp
    w = 1.0_wp
    Pen_i = pen_t(par, T)
    if (on(par, I_PEN)) r_d = V / (V + dot_product(n(2:7), Pen_i))
    if (on(par, I_EPSR) .and. sum(n(2:7)) > 0.0_wp) then
       if (on(par, I_VPEN)) then
          ch = n / (V + dot_product(n(2:7), Pen_i))
       else
          ch = n / V
       end if
       call theta_coll(par, ch(1), ch(2:7), delta_coll(par, T), w, Thj)
    end if
  end subroutine plus_coll_dielectric

  subroutine plus_coll_helmholtz(par, n, V, T, active, A)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: n(7), V, T
    logical, intent(out) :: active
    real(wp), intent(out) :: A
    real(wp) :: Pen_i(6), V_h, Th, Th_j
    active = on(par, I_HELM)
    A = 0.0_wp
    if (.not. active) return
    if (sum(n(2:7)) == 0.0_wp) return
    if (on(par, I_VPEN)) then
       Pen_i = pen_t(par, T)
       V_h = V + dot_product(n(2:7), Pen_i)
    else
       V_h = V
    end if
    call theta_coll(par, n(1) / V_h, n(2:7) / V_h, delta_coll(par, T), Th, Th_j)
    A = n(1) * f(Th) + sum(n(2:7) * 2.0_wp * par%ext(I_NHYD:I_NHYD + 5) * f(Th_j))
  contains
    elemental real(wp) function f(t)
      real(wp), intent(in) :: t
      f = log(t) - 0.5_wp * t + 0.5_wp
    end function f
  end subroutine plus_coll_helmholtz

end module ecpa_plus_hydration
