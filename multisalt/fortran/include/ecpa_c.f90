! ecpa_c.f90 -- Fortran interfaces to the C API of the ecpa libraries (see ecpa.h for the
! meaning of every argument).  Use this module from a simulator written in Fortran and link
! against libecpa, libecpa_plus or libecpa_plus_pr; no source of the library is needed.
!
!   use ecpa_c
!   type(c_ptr) :: h
!   call ecpa_plus_install()                ! ms-eCPA+ libraries only, before loading
!   h = ecpa_create()
!   rc = ecpa_load_params(h, 'ms_ecpa_plus.par'//c_null_char)
module ecpa_c
  use, intrinsic :: iso_c_binding
  implicit none

  type, bind(c) :: ecpa_warm_t
     real(c_double) :: K(3)
     real(c_double) :: Z_aq, Z_gas, eps_r, chi_aq, chi_gas, beta
     integer(c_int) :: valid
  end type ecpa_warm_t

  type, bind(c) :: ecpa_flash_out_t
     integer(c_int) :: converged, errcode
     integer(c_int) :: n_iter_ssi, n_iter_newton
     integer(c_int) :: n_iter_aq_inner, n_iter_gas_inner
     real(c_double) :: K(3), x_aq(3), y_gas(3)
     real(c_double) :: beta, x1w
     real(c_double) :: Z_aq, Z_gas, eps_r, chi_aq, chi_gas
     real(c_double) :: max_residual
     real(c_double) :: fug_aq(3), fug_gas(3), mi_aq(6)
  end type ecpa_flash_out_t

  interface
     function ecpa_create() bind(c, name='ecpa_create') result(h)
       import :: c_ptr
       type(c_ptr) :: h
     end function ecpa_create

     subroutine ecpa_destroy(h) bind(c, name='ecpa_destroy')
       import :: c_ptr
       type(c_ptr), value :: h
     end subroutine ecpa_destroy

     subroutine ecpa_plus_install() bind(c, name='ecpa_plus_install')
     end subroutine ecpa_plus_install

     function ecpa_load_params(h, path) bind(c, name='ecpa_load_params') result(rc)
       import :: c_ptr, c_char, c_int
       type(c_ptr), value :: h
       character(kind=c_char), intent(in) :: path(*)
       integer(c_int) :: rc
     end function ecpa_load_params

     function ecpa_set_param(h, name, vals, n) bind(c, name='ecpa_set_param') result(rc)
       import :: c_ptr, c_char, c_double, c_int
       type(c_ptr), value :: h
       character(kind=c_char), intent(in) :: name(*)
       real(c_double), intent(in) :: vals(*)
       integer(c_int), value :: n
       integer(c_int) :: rc
     end function ecpa_set_param

     function ecpa_get_param(h, name, vals, nmax) bind(c, name='ecpa_get_param') result(rc)
       import :: c_ptr, c_char, c_double, c_int
       type(c_ptr), value :: h
       character(kind=c_char), intent(in) :: name(*)
       real(c_double), intent(out) :: vals(*)
       integer(c_int), value :: nmax
       integer(c_int) :: rc
     end function ecpa_get_param

     function ecpa_stability_flash(h, T, Pbar, z, mi, salinity_convention, warm_in, &
          phases, tpd_min, route, has_flash, out, warm_out) &
          bind(c, name='ecpa_stability_flash') result(rc)
       import :: c_ptr, c_double, c_int, ecpa_flash_out_t
       type(c_ptr), value :: h
       real(c_double), value :: T, Pbar
       real(c_double), intent(in) :: z(3), mi(6)
       integer(c_int), value :: salinity_convention
       type(c_ptr), value :: warm_in
       integer(c_int), intent(out) :: phases
       real(c_double), intent(out) :: tpd_min
       integer(c_int), intent(out) :: route, has_flash
       type(ecpa_flash_out_t), intent(out) :: out
       type(c_ptr), value :: warm_out
       integer(c_int) :: rc
     end function ecpa_stability_flash

     function ecpa_flash_kv(h, T, Pbar, z, mi, salinity_convention, warm_in, out, warm_out) &
          bind(c, name='ecpa_flash_kv') result(rc)
       import :: c_ptr, c_double, c_int, ecpa_flash_out_t
       type(c_ptr), value :: h
       real(c_double), value :: T, Pbar
       real(c_double), intent(in) :: z(3), mi(6)
       integer(c_int), value :: salinity_convention
       type(c_ptr), value :: warm_in
       type(ecpa_flash_out_t), intent(out) :: out
       type(c_ptr), value :: warm_out
       integer(c_int) :: rc
     end function ecpa_flash_kv

     function ecpa_lnphi_aq(h, x_aq, mi, T, P_Pa, v_init, lnphi, v_out, niter) &
          bind(c, name='ecpa_lnphi_aq') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h
       real(c_double), intent(in) :: x_aq(3), mi(6), v_init(3)
       real(c_double), value :: T, P_Pa
       real(c_double), intent(out) :: lnphi(3), v_out(3)
       integer(c_int), intent(out) :: niter
       integer(c_int) :: rc
     end function ecpa_lnphi_aq

     function ecpa_lnphi_gas(h, y_gas, T, P_Pa, Z_init, chi_init, lnphi, v_out) &
          bind(c, name='ecpa_lnphi_gas') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h
       real(c_double), intent(in) :: y_gas(3)
       real(c_double), value :: T, P_Pa, Z_init, chi_init
       real(c_double), intent(out) :: lnphi(3), v_out(2)
       integer(c_int) :: rc
     end function ecpa_lnphi_gas

     function ecpa_rho_brine(h, T, Pbar, mi, v_init, rho, v_out) &
          bind(c, name='ecpa_rho_brine') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h
       real(c_double), value :: T, Pbar
       real(c_double), intent(in) :: mi(6), v_init(3)
       real(c_double), intent(out) :: rho, v_out(3)
       integer(c_int) :: rc
     end function ecpa_rho_brine

     function ecpa_phi_osm(h, salt, m, T, P_Pa, phi) bind(c, name='ecpa_phi_osm') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h
       integer(c_int), value :: salt
       real(c_double), value :: m, T, P_Pa
       real(c_double), intent(out) :: phi
       integer(c_int) :: rc
     end function ecpa_phi_osm

     function ecpa_psat_brine(h, T, m, p0_Pa, lo_fac, hi_fac, Pbar) &
          bind(c, name='ecpa_psat_brine') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h
       real(c_double), value :: T, m, p0_Pa, lo_fac, hi_fac
       real(c_double), intent(out) :: Pbar
       integer(c_int) :: rc
     end function ecpa_psat_brine
     function ecpa_psat_brine_mi(h, T, mi, p0_Pa, lo_fac, hi_fac, Pbar) &
          bind(c, name='ecpa_psat_brine_mi') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h
       real(c_double), value :: T, p0_Pa, lo_fac, hi_fac
       real(c_double), intent(in) :: mi(6)
       real(c_double), intent(out) :: Pbar
       integer(c_int) :: rc
     end function ecpa_psat_brine_mi
     function ecpa_transfer_solve(h, gas, T, Pbar, mi, cubic, kij, s_nacl, s_k, molality, y_h2o) &
          bind(c, name='ecpa_transfer_solve') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h, kij           ! kij: c_null_ptr = published, else c_loc(k(1))
       integer(c_int), value :: gas, cubic
       real(c_double), value :: T, Pbar, s_nacl, s_k
       real(c_double), intent(in) :: mi(6)
       real(c_double), intent(out) :: molality, y_h2o
       integer(c_int) :: rc
     end function ecpa_transfer_solve

     function ecpa_transfer_slot_size() bind(c, name='ecpa_transfer_slot_size') result(n)
       import :: c_int
       integer(c_int) :: n
     end function ecpa_transfer_slot_size

     function ecpa_transfer_bind(h, gas, T, cubic, kij, s_nacl, s_k, saved) &
          bind(c, name='ecpa_transfer_bind') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h, kij, saved
       integer(c_int), value :: gas, cubic
       real(c_double), value :: T, s_nacl, s_k
       integer(c_int) :: rc
     end function ecpa_transfer_bind

     function ecpa_transfer_restore(h, saved) bind(c, name='ecpa_transfer_restore') result(rc)
       import :: c_ptr, c_double, c_int
       type(c_ptr), value :: h
       real(c_double), intent(in) :: saved(*)
       integer(c_int) :: rc
     end function ecpa_transfer_restore
  end interface
end module ecpa_c
