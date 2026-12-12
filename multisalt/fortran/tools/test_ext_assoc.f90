! test_ext_assoc.f90 -- TEST-ONLY extension for the association hook.
! Compiled into a separate library (never into libecpa):
!   make EXT_SRCS=$PWD/tools/test_ext_assoc.f90 LIBNAME=libecpa_testassoc OBJDIR=...
! test_assoc_install(mode, S):
!   mode 1  production-equivalent scheme: CH4 (2, 2, S12A, S12A), CO2 (2, 2, S13, S13)
!   mode 2  one-site CO2: nA = 1, fA = S (exp(epsW/2T) - 1) / (exp(epsW/T) - 1);
!           CH4 production (2, 2, S12A, S12A)
!   mode 0  uninstall
module test_ext_assoc
  use iso_c_binding, only: c_int, c_double
  use ecpa_kinds, only: wp
  use ecpa_params, only: par_t
  use ecpa_extensions, only: assoc_scheme_t, assoc_scheme_hook
  implicit none
  integer, save :: tmode = 0
  real(wp), save :: tS = 0.0_wp
contains
  subroutine test_assoc_install(mode, S) bind(c, name='test_assoc_install')
    integer(c_int), value :: mode
    real(c_double), value :: S
    tmode = mode
    tS = S
    if (mode == 0) then
       assoc_scheme_hook => null()
    else
       assoc_scheme_hook => test_scheme
    end if
  end subroutine test_assoc_install

  subroutine test_scheme(par, T, active, sch)
    type(par_t), intent(in) :: par
    real(wp), intent(in) :: T
    logical, intent(out) :: active
    type(assoc_scheme_t), intent(out) :: sch
    real(wp) :: S13
    active = .true.
    S13 = par%AS13 * (T / par%Tc3)**2 + par%BS13 * (T / par%Tc3) + par%CS13
    sch%nA = [2.0_wp, 2.0_wp]; sch%nD = [2.0_wp, 2.0_wp]
    sch%fA = [par%S12A, S13];  sch%fD = [par%S12A, S13]
    if (tmode == 2) then
       sch%nA(2) = 1.0_wp; sch%nD(2) = 0.0_wp
       sch%fA(2) = tS * (exp(0.5_wp * par%epsW / T) - 1.0_wp) / (exp(par%epsW / T) - 1.0_wp)
       sch%fD(2) = 0.0_wp
    end if
  end subroutine test_scheme
end module test_ext_assoc
