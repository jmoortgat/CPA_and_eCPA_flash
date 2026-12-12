! ecpa_association.f90 -- general Wertheim site balance for water + gas.
! Mirrors ms_ecpa/association.py (see that module for the physics).
!
! Water keeps 2 acceptor (A) + 2 donor (D) sites. Gas slot k (1 = CH4,
! 2 = CO2) carries nA(k) acceptor and nD(k) donor sites and does not
! self-associate; its A sites bond to water's D sites with fA(k)*Delta,
! its D sites to water's A sites with fD(k)*Delta. Z-form quantities:
! DELTAc = delta*P/(R T), so rho*delta = DELTAc/Z. Everything is complex
! so the same code serves the complex-step Jacobian.
!
! Site order in the derivative routines: (a, d, XA_CH4, XA_CO2,
! XD_CH4, XD_CO2).
module ecpa_association
  use ecpa_kinds, only: wp
  use ecpa_extensions, only: assoc_scheme_t
  implicit none
  private
  public :: asc_gas_fractions, asc_solve_donor, asc_acceptor_rhs, &
            asc_solve_all, asc_site_state, asc_fraction_derivatives, &
            asc_permittivity_terms, asc_permittivity_derivatives

contains

  subroutine asc_gas_fractions(a, d, Z, x1, DELTAc, sch, XA, XD)
    complex(wp), intent(in) :: a, d, Z, DELTAc
    real(wp), intent(in) :: x1
    type(assoc_scheme_t), intent(in) :: sch
    complex(wp), intent(out) :: XA(2), XD(2)
    integer :: i
    do i = 1, 2
       XA(i) = Z / (Z + 2.0_wp * x1 * d * sch%fA(i) * DELTAc)
       XD(i) = Z / (Z + 2.0_wp * x1 * a * sch%fD(i) * DELTAc)
    end do
  end subroutine asc_gas_fractions

  ! Water donor fraction at given acceptor fraction (scalar Newton;
  ! g(d) = d - Z/(Z + DELTA S(d)) is strictly increasing).
  function asc_solve_donor(a, Z, xg, x1, DELTAc, sch, d0) result(d)
    complex(wp), intent(in) :: a, Z, DELTAc
    real(wp), intent(in) :: xg(2), x1
    type(assoc_scheme_t), intent(in) :: sch
    complex(wp), intent(in), optional :: d0
    complex(wp) :: d
    complex(wp) :: XA(2), XD(2), s, ds, den, g, dg, step
    integer :: it, i
    if (present(d0)) then
       d = d0
    else
       d = a
    end if
    do it = 1, 100
       call asc_gas_fractions(a, d, Z, x1, DELTAc, sch, XA, XD)
       s = 2.0_wp * x1 * a
       ds = (0.0_wp, 0.0_wp)
       do i = 1, 2
          s = s + xg(i) * sch%nA(i) * sch%fA(i) * XA(i)
          ds = ds - xg(i) * sch%nA(i) * sch%fA(i) * XA(i)**2 &
               * 2.0_wp * x1 * sch%fA(i) * DELTAc / Z
       end do
       den = Z + DELTAc * s
       g = d - Z / den
       dg = 1.0_wp + Z * DELTAc * ds / den**2
       step = g / dg
       d = d - step
       if (abs(real(step, wp)) <= 1.0e-15_wp * max(1.0_wp, abs(real(d, wp)))) exit
    end do
  end function asc_solve_donor

  function asc_acceptor_rhs(a, d, Z, xg, x1, DELTAc, sch) result(anew)
    complex(wp), intent(in) :: a, d, Z, DELTAc
    real(wp), intent(in) :: xg(2), x1
    type(assoc_scheme_t), intent(in) :: sch
    complex(wp) :: anew
    complex(wp) :: XA(2), XD(2), s
    integer :: i
    call asc_gas_fractions(a, d, Z, x1, DELTAc, sch, XA, XD)
    s = 2.0_wp * x1 * d
    do i = 1, 2
       s = s + xg(i) * sch%nD(i) * sch%fD(i) * XD(i)
    end do
    anew = Z / (Z + DELTAc * s)
  end function asc_acceptor_rhs

  ! All fractions at fixed Z by damped substitution from X = 1 (seeds
  ! and branch checks only).
  subroutine asc_solve_all(Z, xg, x1, DELTAc, sch, a, d)
    complex(wp), intent(in) :: Z, DELTAc
    real(wp), intent(in) :: xg(2), x1
    type(assoc_scheme_t), intent(in) :: sch
    complex(wp), intent(out) :: a, d
    complex(wp) :: anew, anext
    integer :: it
    a = (1.0_wp, 0.0_wp); d = (1.0_wp, 0.0_wp)
    do it = 1, 400
       d = asc_solve_donor(a, Z, xg, x1, DELTAc, sch, d)
       anew = asc_acceptor_rhs(a, d, Z, xg, x1, DELTAc, sch)
       anext = 0.5_wp * (a + anew)
       if (abs(real(anext - a, wp)) <= 1.0e-14_wp) then
          a = anext
          exit
       end if
       a = anext
    end do
    d = asc_solve_donor(a, Z, xg, x1, DELTAc, sch, d)
  end subroutine asc_solve_all

  ! h = sum_j x_j sum_s n_s (1 - X_s); lnX(j) = sum_s n_s ln X_s.
  subroutine asc_site_state(a, d, Z, x, DELTAc, sch, XA, XD, h, lnX)
    complex(wp), intent(in) :: a, d, Z, DELTAc
    real(wp), intent(in) :: x(3)
    type(assoc_scheme_t), intent(in) :: sch
    complex(wp), intent(out) :: XA(2), XD(2), h, lnX(3)
    integer :: i
    call asc_gas_fractions(a, d, Z, x(1), DELTAc, sch, XA, XD)
    h = x(1) * 2.0_wp * ((1.0_wp - a) + (1.0_wp - d))
    lnX(1) = 2.0_wp * log(a) + 2.0_wp * log(d)
    lnX(2:3) = (0.0_wp, 0.0_wp)
    do i = 1, 2
       h = h + x(i + 1) * (sch%nA(i) * (1.0_wp - XA(i)) + sch%nD(i) * (1.0_wp - XD(i)))
       if (sch%nA(i) /= 0.0_wp) lnX(i + 1) = lnX(i + 1) + sch%nA(i) * log(XA(i))
       if (sch%nD(i) /= 0.0_wp) lnX(i + 1) = lnX(i + 1) + sch%nD(i) * log(XD(i))
    end do
  end subroutine asc_site_state

  ! Complex Gaussian elimination with partial pivoting (n <= 6).
  subroutine csolve(n, A, b)
    integer, intent(in) :: n
    complex(wp), intent(inout) :: A(n, n), b(n)
    integer :: k, i, p
    complex(wp) :: t, trow(n), f
    do k = 1, n
       p = k
       do i = k + 1, n
          if (abs(A(i, k)) > abs(A(p, k))) p = i
       end do
       if (p /= k) then
          trow = A(k, :); A(k, :) = A(p, :); A(p, :) = trow
          t = b(k); b(k) = b(p); b(p) = t
       end if
       do i = k + 1, n
          f = A(i, k) / A(k, k)
          A(i, k:n) = A(i, k:n) - f * A(k, k:n)
          b(i) = b(i) - f * b(k)
       end do
    end do
    do k = n, 1, -1
       b(k) = (b(k) - sum(A(k, k + 1:n) * b(k + 1:n))) / A(k, k)
    end do
  end subroutine csolve

  ! V d/dV and N d/dN_k of the six site fractions: dX(:, 1) = V, 2..4 =
  ! water, CH4, CO2. Implicit differentiation of
  ! F_s = X_s (1 + sum_t c_st X_t) - 1, c_st = rho x_j(t) n_t f_st delta.
  subroutine asc_fraction_derivatives(a, d, XA, XD, x, rho, delta, sch, &
                                      VddeltadV, NddeltadN, dX)
    complex(wp), intent(in) :: a, d, XA(2), XD(2), rho, delta
    complex(wp), intent(in) :: VddeltadV, NddeltadN(3)
    real(wp), intent(in) :: x(3)
    type(assoc_scheme_t), intent(in) :: sch
    complex(wp), intent(out) :: dX(6, 4)
    integer :: spc(6), s, t, k, na, idx(6), q
    real(wp) :: nn(6), f(6, 6)
    complex(wp) :: Xs(6), cc(6, 6), Jm(6, 6), dc(6, 6), Jr(6, 6), rhs(6), base
    spc = [1, 1, 2, 3, 2, 3]
    nn = [2.0_wp, 2.0_wp, sch%nA(1), sch%nA(2), sch%nD(1), sch%nD(2)]
    Xs = [a, d, XA(1), XA(2), XD(1), XD(2)]
    f = 0.0_wp
    f(1, 2) = 1.0_wp;     f(2, 1) = 1.0_wp
    f(2, 3) = sch%fA(1);  f(3, 2) = sch%fA(1)
    f(2, 4) = sch%fA(2);  f(4, 2) = sch%fA(2)
    f(1, 5) = sch%fD(1);  f(5, 1) = sch%fD(1)
    f(1, 6) = sch%fD(2);  f(6, 1) = sch%fD(2)
    na = 0
    do s = 1, 6
       if (nn(s) /= 0.0_wp) then
          na = na + 1
          idx(na) = s
       end if
    end do
    cc = (0.0_wp, 0.0_wp)
    do s = 1, 6
       do t = 1, 6
          if (f(s, t) /= 0.0_wp) cc(s, t) = rho * x(spc(t)) * nn(t) * f(s, t) * delta
       end do
    end do
    Jm = (0.0_wp, 0.0_wp)
    do s = 1, 6
       Jm(s, s) = 1.0_wp + sum(cc(s, :) * Xs)
       do t = 1, 6
          Jm(s, t) = Jm(s, t) + Xs(s) * cc(s, t)
       end do
    end do
    dX = (0.0_wp, 0.0_wp)
    do k = 0, 3
       if (k == 0) then
          dc = cc * (-1.0_wp + VddeltadV / delta)
       else
          dc = (0.0_wp, 0.0_wp)
          do s = 1, 6
             do t = 1, 6
                if (cc(s, t) /= (0.0_wp, 0.0_wp)) then
                   base = (0.0_wp, 0.0_wp)
                   if (spc(t) == k) base = rho * nn(t) * f(s, t) * delta
                   dc(s, t) = base + cc(s, t) * NddeltadN(k) / delta
                end if
             end do
          end do
       end if
       do s = 1, na
          do t = 1, na
             Jr(s, t) = Jm(idx(s), idx(t))
          end do
          rhs(s) = -Xs(idx(s)) * sum(dc(idx(s), :) * Xs)
       end do
       call csolve(na, Jr(1:na, 1:na), rhs(1:na))
       do q = 1, na
          dX(idx(q), k + 1) = rhs(q)
       end do
    end do
  end subroutine asc_fraction_derivatives

  subroutine asc_permittivity_terms(a, d, XA, XD, x, rho, delta, sch, Pww, Pk)
    complex(wp), intent(in) :: a, d, XA(2), XD(2), rho, delta
    real(wp), intent(in) :: x(3)
    type(assoc_scheme_t), intent(in) :: sch
    complex(wp), intent(out) :: Pww, Pk(2)
    integer :: i
    Pww = 2.0_wp * rho * x(1) * delta * a * d
    do i = 1, 2
       Pk(i) = 0.5_wp * rho * x(i + 1) * delta &
               * (sch%nD(i) * sch%fD(i) * a * XD(i) + sch%nA(i) * sch%fA(i) * d * XA(i))
    end do
  end subroutine asc_permittivity_terms

  ! Derivatives of Pww and Pw = Pww + Pk(1) + Pk(2). Index 1 = V, 2..4 =
  ! N_water, N_CH4, N_CO2. No division by x_k.
  subroutine asc_permittivity_derivatives(a, d, XA, XD, x, rho, delta, sch, &
                                          dX, VddeltadV, NddeltadN, dPww, dPw)
    complex(wp), intent(in) :: a, d, XA(2), XD(2), rho, delta
    complex(wp), intent(in) :: dX(6, 4), VddeltadV, NddeltadN(3)
    real(wp), intent(in) :: x(3)
    type(assoc_scheme_t), intent(in) :: sch
    complex(wp), intent(out) :: dPww(4), dPw(4)
    integer :: k, i
    complex(wp) :: rel, dens, g, dg, pk
    do k = 1, 4
       if (k == 1) then
          rel = VddeltadV / delta
       else
          rel = NddeltadN(k - 1) / delta
       end if
       ! water-water
       if (k == 1) then
          dens = -rho * x(1)
       else if (k == 2) then
          dens = rho
       else
          dens = (0.0_wp, 0.0_wp)
       end if
       dPww(k) = dens * 2.0_wp * delta * a * d &
                 + 2.0_wp * rho * x(1) * delta * (rel * a * d + dX(1, k) * d + a * dX(2, k))
       dPw(k) = dPww(k)
       do i = 1, 2
          if (k == 1) then
             dens = -rho * x(i + 1)
          else if (k == i + 2) then
             dens = rho
          else
             dens = (0.0_wp, 0.0_wp)
          end if
          g = sch%nD(i) * sch%fD(i) * a * XD(i) + sch%nA(i) * sch%fA(i) * d * XA(i)
          dg = sch%nD(i) * sch%fD(i) * (dX(1, k) * XD(i) + a * dX(4 + i, k)) &
               + sch%nA(i) * sch%fA(i) * (dX(2, k) * XA(i) + d * dX(2 + i, k))
          pk = 0.5_wp * delta * (dens * g + rho * x(i + 1) * (rel * g + dg))
          dPw(k) = dPw(k) + pk
       end do
    end do
  end subroutine asc_permittivity_derivatives

end module ecpa_association
