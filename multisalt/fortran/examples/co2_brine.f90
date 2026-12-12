! co2_brine.f90 -- the C example (co2_brine.c) in Fortran, through the ecpa_c interface module.
!
!   ./co2_brine_f <file.par> [T_K] [P_bar] [m_NaCl]
!
! Compile with -DECPA_PLUS (and the preprocessor, e.g. gfortran -cpp) when linking an
! ms-eCPA+ library.  Build: see fortran/LIBRARY.md.
program co2_brine
  use, intrinsic :: iso_c_binding
  use ecpa_c
  implicit none
  type(c_ptr) :: h
  type(ecpa_flash_out_t) :: f
  character(len=1024) :: par, arg
  real(c_double) :: T, P, m, mi(6), z(3), tpd, Mw(1), rho, v_init(3), v_out(3), xsf, zg
  real(c_double), parameter :: ladder(5) = [0.05d0, 0.10d0, 0.02d0, 0.20d0, 0.30d0]
  integer(c_int) :: rc, phases, route, has_flash
  integer :: k
  logical :: found

  if (command_argument_count() < 1) stop 'usage: co2_brine_f <file.par> [T_K] [P_bar] [m_NaCl]'
  call get_command_argument(1, par)
  T = 323.15d0; P = 100.0d0; m = 1.0d0
  if (command_argument_count() >= 2) then; call get_command_argument(2, arg); read(arg, *) T; end if
  if (command_argument_count() >= 3) then; call get_command_argument(3, arg); read(arg, *) P; end if
  if (command_argument_count() >= 4) then; call get_command_argument(4, arg); read(arg, *) m; end if
  mi = [m, m, 0d0, 0d0, 0d0, 0d0]            ! Na+, Cl-, K+, Ca2+, Mg2+, SO4--

#ifdef ECPA_PLUS
  call ecpa_plus_install()                     ! before loading an ms-eCPA+ parameter file
#endif
  h = ecpa_create()
  rc = ecpa_load_params(h, trim(par)//c_null_char)
  if (rc /= 0) stop 'ecpa_load_params failed'
  rc = ecpa_get_param(h, 'Mw'//c_null_char, Mw, 1_c_int)

  ! published route: stability test + flash over a ladder of feed CO2 fractions
  found = .false.
  do k = 1, size(ladder)
     zg = ladder(k)
     z = [1d0 - zg, 0d0, zg]
     rc = ecpa_stability_flash(h, T, P, z, mi, 0_c_int, c_null_ptr, phases, tpd, route, &
                               has_flash, f, c_null_ptr)
     if (rc /= 0 .or. phases /= 2 .or. has_flash == 0 .or. f%converged == 0) cycle
     xsf = f%x_aq(3) / (f%x_aq(1) + f%x_aq(3))
     if (abs(xsf - zg) < 1d-7) cycle           ! feed-copy artifact
     found = .true.
     exit
  end do
  if (found) then
     write(*, '(a, f8.2, a, f8.2, a, f6.3, a)') 'T=', T, ' K  P=', P, ' bar  m_NaCl=', m, ' mol/kg'
     write(*, '(a, es18.10, a)') 'CO2 molality ', f%x_aq(3) / (f%x_aq(1) * Mw(1)), ' mol/kg'
     write(*, '(a, es18.10)') 'y_H2O (gas)  ', f%y_gas(1)
  else
     write(*, *) 'no two-phase split'
  end if
  v_init = 0d0
  if (ecpa_rho_brine(h, T, P, mi, v_init, rho, v_out) == 0) &
     write(*, '(a, es18.10, a)') 'brine density', rho, ' kg/m3'
  call ecpa_destroy(h)
end program co2_brine
