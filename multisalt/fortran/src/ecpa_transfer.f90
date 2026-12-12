! ecpa_transfer.f90 -- transfer gases N2, H2, C2H6, C3H8 in the compiled library.
!
! The Fortran counterpart of ms_ecpa/transfer.py, operation for operation (same constants --
! generated into ecpa_transfer_data.f90 -- same formulas, same evaluation order, same
! solves), so that the two agree to the last bit on the same parameter state:
!   * transfer_bind: re-bind the CH4 slot to a gas from the context's CURRENT CH4-ion
!     energies (Tc rescale, Setschenow factors; Coelho U(T) for H2) with the cubic's rule
!     for b, a0, m (SRK, or PR = Robinson-Peng); the previous slot is saved;
!   * transfer_restore: put a saved slot back;
!   * transfer_solve: the published solves -- feed ladder, degenerate-split screen and
!     feed-independence probe (N2, C2H6, C3H8); H2 with its near-dew rescue;
!   * transfer_domain: the brine domain each gas was validated on.
! Gas codes: 1 N2, 2 H2, 3 C2H6, 4 C3H8.  Cubic: 0 SRK, 1 PR.
module ecpa_transfer
  use ecpa_kinds, only: wp
  use ecpa_params, only: par_t, set_param, get_param
  use ecpa_stability, only: stabflash_t, stabres_t, stability_flash
  use ecpa_transfer_data
  implicit none
  private
  public :: SLOT_SIZE, transfer_bind, transfer_restore, transfer_solve, transfer_domain

  !> doubles needed to save the CH4 slot: 13 scalars, A_U2i(6), B_U2i(6), omega_wilson(3)
  integer, parameter :: SLOT_SIZE = 28
  character(len=4), parameter :: SNAMES(13) = [character(len=4) :: 'Tc2', 'Pc2', 'w2', &
       'b2', 'a02', 'c12', 'Mh', 'pol2', 'Ak12', 'Bk12', 'Ck12', 'k23', 'S12A']

contains

  real(wp) function pget1(par, name) result(v)
    type(par_t), intent(in) :: par
    character(len=*), intent(in) :: name
    real(wp) :: buf(36)
    integer :: nv, ierr
    nv = 36
    call get_param(par, name, buf, nv, ierr)
    v = buf(1)
  end function pget1

  subroutine pgetn(par, name, out, n)
    type(par_t), intent(in) :: par
    character(len=*), intent(in) :: name
    integer, intent(in) :: n
    real(wp), intent(out) :: out(n)
    real(wp) :: buf(36)
    integer :: nv, ierr
    nv = 36
    call get_param(par, name, buf, nv, ierr)
    out = buf(1:n)
  end subroutine pgetn

  subroutine pset(par, name, vals)
    type(par_t), intent(inout) :: par
    character(len=*), intent(in) :: name
    real(wp), intent(in) :: vals(:)
    integer :: ierr
    call set_param(par, name, vals, size(vals), ierr)
  end subroutine pset

  pure real(wp) function pr_m(w)
    real(wp), intent(in) :: w
    if (w <= 0.491_wp) then
       pr_m = 0.37464_wp + 1.54226_wp * w - 0.26992_wp * w ** 2
    else
       pr_m = 0.379642_wp + 1.48503_wp * w - 0.164423_wp * w ** 2 + 0.016666_wp * w ** 3
    end if
  end function pr_m

  !> 0 = supported (m_na returned); 3 = outside the validated brine domain; 4 = bad gas
  subroutine transfer_domain(gas, mi, m_na, ierr)
    integer, intent(in) :: gas
    real(wp), intent(in) :: mi(6)
    real(wp), intent(out) :: m_na
    integer, intent(out) :: ierr
    m_na = mi(1)
    ierr = 0
    if (gas < 1 .or. gas > NGAS) then
       ierr = 4; return
    end if
    if (mi(4) /= 0.0_wp .or. mi(5) /= 0.0_wp .or. mi(6) /= 0.0_wp) ierr = 3
    if (.not. abs(mi(1) + mi(3) - mi(2)) < 1.0e-9_wp * max(1.0_wp, mi(2))) ierr = 3
    if (mi(3) > 0.0_wp .and. (gas == 1 .or. gas == 2)) ierr = 3
    if (mi(1) > 0.0_wp .and. mi(3) > 0.0_wp) ierr = 3
  end subroutine transfer_domain

  subroutine save_slot(par, saved)
    type(par_t), intent(in) :: par
    real(wp), intent(out) :: saved(SLOT_SIZE)
    integer :: i
    do i = 1, 13
       saved(i) = pget1(par, trim(SNAMES(i)))
    end do
    call pgetn(par, 'A_U2i', saved(14:19), 6)
    call pgetn(par, 'B_U2i', saved(20:25), 6)
    call pgetn(par, 'omega_wilson', saved(26:28), 3)
  end subroutine save_slot

  subroutine transfer_restore(par, saved)
    type(par_t), intent(inout) :: par
    real(wp), intent(in) :: saved(SLOT_SIZE)
    integer :: i
    do i = 1, 13
       call pset(par, trim(SNAMES(i)), saved(i:i))
    end do
    call pset(par, 'A_U2i', saved(14:19))
    call pset(par, 'B_U2i', saved(20:25))
    call pset(par, 'omega_wilson', saved(26:28))
  end subroutine transfer_restore

  !> Re-bind the CH4 slot to gas at temperature T.  kij / s_nacl / s_k override the
  !> published values when have_kij / >= 0 (a refitted gas, or a model with its own kij).
  subroutine transfer_bind(par, gas, T, cubic, have_kij, kij, s_nacl, s_k, saved)
    type(par_t), intent(inout) :: par
    integer, intent(in) :: gas, cubic
    real(wp), intent(in) :: T, kij(3), s_nacl, s_k
    logical, intent(in) :: have_kij
    real(wp), intent(out) :: saved(SLOT_SIZE)
    real(wp) :: R, Tc, Pc, w, b_, a0_, m_, k(3), A(6), B(6), scale(6), sn, sk, U, om(3)
    call save_slot(par, saved)
    R = pget1(par, 'R')
    Tc = G_TC(gas); Pc = G_PC(gas); w = G_W(gas)
    if (cubic == 1) then
       b_ = OMEGA_B_PR * R * Tc / Pc
       a0_ = OMEGA_A_PR * R ** 2 * Tc ** 2 / Pc
       m_ = pr_m(w)
    else
       b_ = 0.08664_wp * R * Tc / Pc
       a0_ = 0.42748_wp * R ** 2 * Tc ** 2 / Pc
       m_ = 0.480_wp + 1.574_wp * w - 0.176_wp * w ** 2
    end if
    k = G_KIJ(:, gas)
    if (have_kij) k = kij
    call pset(par, 'Tc2', [Tc]); call pset(par, 'Pc2', [Pc]); call pset(par, 'w2', [w])
    call pset(par, 'b2', [b_]); call pset(par, 'a02', [a0_]); call pset(par, 'c12', [m_])
    call pset(par, 'Mh', [G_M(gas)]); call pset(par, 'pol2', [G_POL(gas)])
    call pset(par, 'Ak12', [k(1)]); call pset(par, 'Bk12', [k(2)]); call pset(par, 'Ck12', [k(3)])
    call pset(par, 'k23', [G_K23(gas)]); call pset(par, 'S12A', [0.0_wp])
    if (gas == 2) then                                   ! H2: Coelho U(T), Na+/Cl- only
       U = H2_DU_REF + H2_ALPHA_K * R * ((1.0_wp - T / H2_TALFA) ** 2 &
                                         - (1.0_wp - H2_TREF / H2_TALFA) ** 2)
       A = 0.0_wp
       B = [U, U, 0.0_wp, 0.0_wp, 0.0_wp, 0.0_wp]
    else
       sn = G_SNACL(gas)
       if (s_nacl >= 0.0_wp) sn = s_nacl
       sk = G_SK(gas)
       if (s_k >= 0.0_wp .and. G_SK(gas) >= 0.0_wp) sk = s_k
       scale = 1.0_wp
       if (gas == 1) then
          scale(1) = sn; scale(2) = sn                   ! N2: Na, Cl; others pure transfer
       else
          scale = sn                                     ! all ions, then K+ by s_K
          if (sk >= 0.0_wp) scale(3) = sk
       end if
       A = saved(14:19) * (Tc / TC_CH4) * scale
       B = saved(20:25) * scale
    end if
    call pset(par, 'A_U2i', A)
    call pset(par, 'B_U2i', B)
    om = saved(26:28)
    om(2) = w
    call pset(par, 'omega_wilson', om)
  end subroutine transfer_bind

  !> One stability_flash feed with the gas in the CH4 slot.
  subroutine one_flash(par, T, P, mi, zg, ok, x_aq, y_gas, beta, converged)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T, P, mi(6), zg
    logical, intent(out) :: ok, converged
    real(wp), intent(out) :: x_aq(3), y_gas(3), beta
    type(stabflash_t) :: sf
    type(stabres_t) :: st
    call stability_flash(par, T, P, [1.0_wp - zg, zg, 0.0_wp], mi, sf, st)
    ok = (sf%route /= -1 .and. sf%phases == 2 .and. sf%has_flash)
    x_aq = 0.0_wp; y_gas = 0.0_wp; beta = 0.0_wp; converged = .false.
    if (ok) then
       x_aq = sf%flash%x_aq; y_gas = sf%flash%y_gas; beta = sf%flash%beta
       converged = sf%flash%converged
    end if
  end subroutine one_flash

  !> Published solve; the gas must already be bound.  ok = .false. when unsolved.
  subroutine transfer_solve(par, gas, T, P, mi_in, molality, y_h2o, ok)
    type(par_t), intent(in) :: par
    integer, intent(in) :: gas
    real(wp), intent(in) :: T, P, mi_in(6)
    real(wp), intent(out) :: molality, y_h2o
    logical, intent(out) :: ok
    real(wp) :: Mw, mi(6)
    Mw = pget1(par, 'Mw')
    mi = mi_in
    if (gas == 2) then
       mi = [mi_in(1), mi_in(1), 0.0_wp, 0.0_wp, 0.0_wp, 0.0_wp]
       call solve_h2(par, T, P, mi, Mw, molality, y_h2o, ok)
    else
       call solve_ladder(par, T, P, mi, Mw, molality, y_h2o, ok)
    end if
    if (ok) ok = (molality == molality .and. molality > 0.0_wp)
  end subroutine transfer_solve

  subroutine ladder_one(par, T, P, mi, Mw, zg, got, m, y)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T, P, mi(6), Mw, zg
    logical, intent(out) :: got
    real(wp), intent(out) :: m, y
    logical :: ok, conv
    real(wp) :: x(3), yg(3), beta, x1w, x2w
    got = .false.; m = 0.0_wp; y = 0.0_wp
    call one_flash(par, T, P, mi, zg, ok, x, yg, beta, conv)
    if (.not. ok .or. .not. conv) return
    x1w = x(1); x2w = x(2)
    if (.not. (x1w > 0.0_wp .and. x2w == x2w .and. abs(x2w) <= huge(x2w) .and. x2w > 0.0_wp)) return
    if (abs(x2w / (x1w + x2w) - zg) < 1.0e-3_wp * zg) return     ! feed-copy artifact
    got = .true.
    m = x2w / (x1w * Mw)
    y = yg(1)
  end subroutine ladder_one

  subroutine solve_ladder(par, T, P, mi, Mw, m0, y0, ok)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T, P, mi(6), Mw
    real(wp), intent(out) :: m0, y0
    logical, intent(out) :: ok
    integer, parameter :: NZ = size(Z_GAS_RETRIES)
    integer :: i, j, k, nrest, order(NZ)
    real(wp) :: zg0, key(NZ), m1, y1, tmp
    logical :: got
    integer :: itmp
    ok = .false.; m0 = 0.0_wp; y0 = 0.0_wp; zg0 = 0.0_wp
    do i = 1, NZ
       call ladder_one(par, T, P, mi, Mw, Z_GAS_RETRIES(i), got, m0, y0)
       if (got) then
          zg0 = Z_GAS_RETRIES(i)
          exit
       end if
    end do
    if (.not. got) return
    ! the remaining rungs, furthest from the primary feed (in log) first; stable on ties
    nrest = NZ - i
    do j = 1, nrest
       order(j) = i + j
       key(j) = -abs(log(Z_GAS_RETRIES(i + j) / zg0))
    end do
    do j = 2, nrest                                     ! stable insertion sort on key
       k = j
       do while (k > 1)
          if (key(k) < key(k - 1)) then
             tmp = key(k); key(k) = key(k - 1); key(k - 1) = tmp
             itmp = order(k); order(k) = order(k - 1); order(k - 1) = itmp
             k = k - 1
          else
             exit
          end if
       end do
    end do
    do j = 1, nrest
       call ladder_one(par, T, P, mi, Mw, Z_GAS_RETRIES(order(j)), got, m1, y1)
       if (got) then
          ok = (abs(m1 / m0 - 1.0_wp) <= FEED_RTOL)
          return
       end if
    end do
  end subroutine solve_ladder

  subroutine solve_h2(par, T, P, mi, Mw, m, y, ok)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T, P, mi(6), Mw
    real(wp), intent(out) :: m, y
    logical, intent(out) :: ok
    real(wp) :: pr(5, 2), r1(5), r2(5), x(3), yg(3), beta, y_est, d1, d2, w, x2w
    logical :: fok, conv, h1, h2
    integer :: i, np
    ok = .false.; m = 0.0_wp; y = 0.0_wp; np = 0
    do i = 1, size(H2_Z_RETRIES)
       call one_flash(par, T, P, mi, H2_Z_RETRIES(i), fok, x, yg, beta, conv)
       if (fok) then
          np = np + 1
          pr(:, np) = [x(1), x(2), yg(1), yg(2), beta]
       end if
       if (np == 2) exit
    end do
    if (np == 0) return
    if (np == 2) then
       if (pr(5, 1) < H2_BETA_INTERIOR .and. pr(5, 2) < H2_BETA_INTERIOR .and. &
           abs(pr(2, 1) / pr(2, 2) - 1.0_wp) < H2_FEED_RTOL) then
          m = pr(2, 1) / (pr(1, 1) * Mw); y = pr(3, 1); ok = .true.
          return
       end if
    end if
    y_est = pr(4, 1)                                    ! near-dew rescue
    call one_flash(par, T, P, mi, 0.95_wp * y_est, h1, x, yg, beta, conv)
    r1 = [x(1), x(2), yg(1), yg(2), beta]
    call one_flash(par, T, P, mi, 0.99_wp * y_est, h2, x, yg, beta, conv)
    r2 = [x(1), x(2), yg(1), yg(2), beta]
    if (h1 .and. h2) then
       d1 = r1(4) - 0.95_wp * y_est
       d2 = r2(4) - 0.99_wp * y_est
       if (abs(d1 - d2) > 1.0e-12_wp) then
          w = d2 / (d1 - d2)
          x2w = r2(2) + (r2(2) - r1(2)) * w
          y = r2(3) + (r2(3) - r1(3)) * w
       else
          x2w = r2(2); y = r2(3)
       end if
       m = x2w / (r2(1) * Mw); ok = .true.
    else if (h2) then
       m = r2(2) / (r2(1) * Mw); y = r2(3); ok = .true.
    else if (h1) then
       m = r1(2) / (r1(1) * Mw); y = r1(3); ok = .true.
    end if
  end subroutine solve_h2

end module ecpa_transfer
