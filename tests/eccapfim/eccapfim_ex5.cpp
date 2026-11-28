#include "src/impls/eccapfim/simulation.h"
#include "src/utils/configuration.h"
#include "tests/common.h"

static constexpr char help[] =
  "Mass matrix field preconditioner of \"eccapfim\" implementation. The case\n"
  "of eccapfim_ex4 is shortened to 10 cycles: maxwellian electrons with\n"
  "T=100 eV in a periodic cube L=5.0 (N=10), dt=1.5. Without the\n"
  "preconditioner Anderson needs about 34 iterations per step, with it about\n"
  "4. The energy and the charge must be conserved as without it.\n";

static constexpr PetscInt max_iterations = 8;

void overwrite_config();

int main(int argc, char** argv)
{
  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, nullptr, help));

  overwrite_config();
  Configuration::save(get_out_dir(__FILE__));

  eccapfim::Simulation simulation;
  PetscCall(simulation.initialize());
  PetscCall(simulation.calculate());
  PetscCall(simulation.finalize());

  PetscReal iterations;
  PetscCall(max_abs_column(__FILE__, "convergence_history.txt", "NItNum", iterations));

  PetscCheck(iterations <= max_iterations, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "Preconditioned field iteration is too slow: %g iterations, expected at most %" PetscInt_FMT, iterations, max_iterations);

  PetscReal max_wK, max_drift;
  PetscCall(max_abs_column(__FILE__, "energy.txt", "wK_electrons", max_wK));
  PetscCall(max_abs_column(__FILE__, "energy_conservation.txt", "dE+dB+dK", max_drift, true));

  PetscCheck(max_drift < 1e-6 * max_wK, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "Total energy is not conserved, max drift: %g, max wK: %g", max_drift, max_wK);

  PetscReal max_dQ;
  PetscCall(max_abs_column(__FILE__, "charge_conservation.txt", "N2dQ_tot", max_dQ));

  PetscCheck(max_dQ < 1e-12, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "Charge is not conserved, max error: %g", max_dQ);

  PetscCall(PetscFinalize());
  PetscFunctionReturn(PETSC_SUCCESS);
}

void overwrite_config()
{
  dx = 0.5;
  geom_nx = 10;
  geom_x = geom_nx * dx;

  dt = 1.5;
  geom_nt = 10;
  geom_t = geom_nt * dt;

  Configuration::overwrite({
    {"Simulation", "eccapfim"},
    {"OutputDirectory", get_out_dir(__FILE__)},
    {
      "FieldSolver",
      {{"preconditioner",
        {
          {"name", "mass_matrix"},     // "none" or "mass_matrix".
          {"every_iteration", false},  // L at each SNES iteration.
          {"check", false},            // MassMatrixErr column.
          {"quasi_newton", false},     // Steps without acceleration.
          {"rtol", 1e-3},              // KSP: |r| below rtol |rhs|.
          {"maxit", 1000},             // KSP: iteration limit.
        }}},
    },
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
      {{
        {"sort_name", "electrons"},
        {"Np", 10},
        {"n", +1.0},
        {"q", -1.0},
        {"m", +1.0},
        {"T", +0.1},
      }},
    },
    {
      "Presets",
      {{
        {"command", "SetParticles"},
        {"particles", "electrons"},
        {"coordinate", {{"name", "CoordinateInBox"}}},
        {"momentum", {{"name", "MaxwellianMomentum"}, {"tov", true}}},
      }},
    },
  });
}
