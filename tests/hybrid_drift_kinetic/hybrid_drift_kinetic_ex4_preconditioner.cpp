#include "src/impls/hybrid_drift_kinetic/simulation.h"
#include "src/utils/configuration.h"
#include "tests/common.h"

static constexpr char help[] =
  "Mass matrix field preconditioner of \"hybrid_drift_kinetic\".\n"
  "Kinetic ions (m=100) and drift-kinetic electrons with T=0.1 in B=1 along\n"
  "z, 8 markers per cell each, are advanced for 2 steps in periodic\n"
  "boundaries, dx = dt = 10, so that w_pe dt = W_e dt = 10 and c dt / dx = 1.\n"
  "Without the preconditioner NGMRES needs about 220 iterations per step,\n"
  "with it 6-8. The energy balance and the continuity equation must hold\n"
  "as without it. The mass matrix must reproduce the response of the\n"
  "particles dt/2 dJ for frozen trajectories within a few per cent.\n";

static constexpr PetscReal temperature = 0.1;
static constexpr PetscReal B0 = 1;
static constexpr PetscInt max_iterations = 12;
static constexpr PetscReal max_response_error = 2e-2;

void overwrite_config();

int main(int argc, char** argv)
{
  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, nullptr, help));

  overwrite_config();
  Configuration::save(get_out_dir(__FILE__));

  hybrid_drift_kinetic::Simulation simulation;
  PetscCall(simulation.initialize());
  PetscCall(simulation.calculate());
  PetscCall(simulation.finalize());

  PetscReal iterations;
  PetscCall(max_abs_column(__FILE__, "convergence_history.txt", "NItNum", iterations));

  PetscCheck(iterations <= max_iterations, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "Preconditioned field iteration is too slow: %g iterations, expected at most %" PetscInt_FMT, iterations, max_iterations);

  PetscReal response_error;
  PetscCall(max_abs_column(__FILE__, "convergence_history.txt", "MassMatrixErr", response_error));

  PetscCheck(response_error < max_response_error, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "Mass matrix differs from the particle response: %g, expected below %g", response_error, max_response_error);

  PetscReal max_dK, max_err, max_dQ;
  PetscCall(max_abs_column(__FILE__, "energy_conservation.txt", "dK", max_dK));
  PetscCall(max_abs_column(__FILE__, "energy_conservation.txt", "dE+dB+dK", max_err));
  PetscCall(max_abs_column(__FILE__, "charge_conservation.txt", "N2dQ_tot", max_dQ));

  PetscCheck(max_dK > 1e-6, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "Kinetic energy change is too small to be checked: %g", max_dK);

  PetscCheck(max_err < 1e-4 * max_dK, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "Energy balance is violated, max error: %g, max dK: %g", max_err, max_dK);

  PetscCheck(max_dQ < 1e-10, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "Charge is not conserved, max error: %g", max_dQ);

  PetscCall(PetscFinalize());
  PetscFunctionReturn(PETSC_SUCCESS);
}

void overwrite_config()
{
  dx = 10.0;
  geom_nx = 8;
  geom_x = geom_nx * dx;

  dt = 10.0;
  geom_nt = 2;
  geom_t = geom_nt * dt;

  Configuration::overwrite({
    {"Simulation", "hybrid_drift_kinetic"},
    {"OutputDirectory", get_out_dir(__FILE__)},
    {
      "FieldSolver",
      {
        {"atol", 1e-13},  // SNES: |F| below atol.
        {"rtol", 1e-13},  // SNES: |F| below rtol |F_0|.
        {"maxit", 1000},  // SNES: iteration limit.
        {"preconditioner",
          {
            {"name", "mass_matrix"},     // "none" or "mass_matrix".
            {"every_iteration", false},  // L at each SNES iteration.
            {"check", true},             // MassMatrixErr column.
            {"quasi_newton", false},     // Steps without acceleration.
            {"rtol", 1e-3},              // KSP: |r| below rtol |rhs|.
            {"maxit", 1000},             // KSP: iteration limit.
          }},
      },
    },
    {"DriftKineticPush", {{"coord_is_gc", true}}},
    {
      "Geometry",
      {
        {"x", geom_x},
        {"y", geom_x},
        {"z", geom_x},
        {"t", geom_t},
        {"dx", dx},
        {"dy", dx},
        {"dz", dx},
        {"dt", dt},
        {"diagnose_period", dt},
        {"da_boundary_x", "DM_BOUNDARY_PERIODIC"},
        {"da_boundary_y", "DM_BOUNDARY_PERIODIC"},
        {"da_boundary_z", "DM_BOUNDARY_PERIODIC"},
      },
    },
    {
      "Particles",
      {
        {
          {"sort_name", "ions"},
          {"model", "kinetic"},  // Crank-Nicolson push.
          {"Np", 8},
          {"n", 1},
          {"q", 1},
          {"m", 100},
          {"T", temperature},
          {"push",
            {
              {"atol", 1e-15},  // Push: residual below atol + rtol r_0,
              {"rtol", 1e-15},  // where r_0 is the initial residual.
            }},
        },
        {
          {"sort_name", "electrons"},
          {"model", "drift_kinetic"},  // Drift-kinetic push.
          {"Np", 8},
          {"n", +1.0},
          {"q", -1.0},
          {"m", +1.0},
          {"T", temperature},
          {"push",
            {
              {"atol", 1e-15},  // Push: residual below atol + rtol r_0,
              {"rtol", 1e-15},  // where r_0 is the initial residual.
            }},
        },
      },
    },
    {
      "Presets",
      {
        {
          {"command", "SetField"},
          {"field", "B"},
          {"setter", {{"name", "SetUniformField"}, {"value", {0.0, 0.0, B0}}}},
        },
        {
          {"command", "SetParticles"},
          {"particles", "ions"},
          {"paired_with", "electrons"},
          {"coordinate", {{"name", "CoordinateInBox"}}},
          {"momentum", {{"name", "MaxwellianMomentum"}, {"tov", true}}},
          {"momentum_paired", {{"name", "MaxwellianMomentum"}, {"tov", true}}},
        },
      },
    },
  });
}
