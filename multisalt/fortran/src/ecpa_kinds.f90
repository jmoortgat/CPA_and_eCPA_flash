! ecpa_kinds.f90 -- precision kinds for the eCPA multi-salt Fortran port.
! F2008, no vendor extensions.
module ecpa_kinds
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  public
  integer, parameter :: wp = real64
  !> Molar gas constant, exact SI value (= N_A k_B).  Used only where a routine has no
  !> parameter record (the liquid-volume start guesses); the model reads R from the
  !> .par file, which holds the same value.
  real(wp), parameter :: R_GAS = 8.31446261815324_wp
end module ecpa_kinds
