cmake_minimum_required(VERSION 3.10)

set(smoke_tests
  eccapfim_ex1
)

set(sanity_tests
  eccapfim_ex2
  eccapfim_ex3
)

set(regression_tests
  eccapfim_ex4
)

# Setting snes options manually to stabilize the result
set(snes_opt
    -snes_type anderson
    -snes_anderson_m 40
    -snes_anderson_restart 40
    -snes_anderson_beta 0.65

    -snes_atol 1e-10
    -snes_rtol 1e-10
    -snes_stol 1e-6
    -snes_max_it 35

    -snes_ksp_ew
    -snes_ksp_ew_version 3
    -snes_ksp_ew_rtol0 0.1
    -snes_ksp_ew_rtolmax 0.9
    -snes_ksp_ew_gamma 0.9
    -snes_ksp_ew_alpha 1.5
    -snes_ksp_ew_alpha2 1.5
    -snes_ksp_ew_threshold 0.1
)

foreach(level smoke sanity regression)
  foreach(test ${${level}_tests})
    add_executable(${test}.out ${test}.cpp)
    target_link_libraries(${test}.out ${PROJECT_NAME})

    add_test(NAME "${test}" COMMAND ./${test}.out ${snes_opt})
    set_property(TEST "${test}" PROPERTY LABELS ${level} impls eccapfim)
    set_property(TEST "${test}" PROPERTY RESOURCE_LOCK "${test}")

    add_test(NAME "${test}_mpi_x2" COMMAND mpiexec -np 2 ./${test}.out ${snes_opt} -da_processors_x 2)
    set_property(TEST "${test}_mpi_x2" PROPERTY LABELS ${level} impls eccapfim mpi)
    set_property(TEST "${test}_mpi_x2" PROPERTY RESOURCE_LOCK "${test}")
  endforeach()
endforeach()

set_property(TEST ${regression_tests} PROPERTY DEPENDS "${smoke_tests};${sanity_tests}")

# The mass matrix preconditioner needs `-snes_anderson_beta 1` (the default):
# with damping Anderson mixes the preconditioned point but keeps its function.
set(test eccapfim_ex5)
set(npc_opt
    -snes_type anderson
    -snes_anderson_m 40
    -snes_anderson_restart 40
    -snes_atol 1e-10
    -snes_rtol 1e-10
    -snes_stol 1e-6
    -snes_max_it 35
)
add_executable(${test}.out ${test}.cpp)
target_link_libraries(${test}.out ${PROJECT_NAME})
add_test(NAME ${test} COMMAND mpiexec -np 1 ./${test}.out ${npc_opt})
set_property(TEST ${test} PROPERTY LABELS sanity impls eccapfim)
set_property(TEST ${test} PROPERTY RESOURCE_LOCK ${test})
add_test(NAME ${test}_mpi_x2 COMMAND mpiexec -np 2 ./${test}.out ${npc_opt} -da_processors_x 2)
set_property(TEST ${test}_mpi_x2 PROPERTY LABELS sanity impls eccapfim mpi)
set_property(TEST ${test}_mpi_x2 PROPERTY RESOURCE_LOCK ${test})

# Three ranks along z, the particles crossing the periodic boundary at z = 0
# are sent to the opposite neighbour.
set(test eccapfim_ex6)
add_executable(${test}.out ${test}.cpp)
target_link_libraries(${test}.out ${PROJECT_NAME})
add_test(NAME ${test}_mpi_z3 COMMAND mpiexec -np 3 ./${test}.out ${snes_opt} -da_processors_x 1 -da_processors_y 1 -da_processors_z 3)
set_property(TEST ${test}_mpi_z3 PROPERTY LABELS sanity impls eccapfim mpi)
set_property(TEST ${test}_mpi_z3 PROPERTY RESOURCE_LOCK ${test})
