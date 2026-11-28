#include "simulation.h"

#include "src/impls/hybrid_drift_kinetic/diagnostic.h"
#include "src/utils/configuration.h"
#include "src/utils/utils.h"

namespace hybrid_drift_kinetic {

PetscErrorCode Simulation::initialize_implementation()
{
  PetscFunctionBeginUser;
  PetscCall(drift_kinetic::Simulation::initialize_implementation());

  PetscReal field_atol, field_rtol;
  PetscCall(SNESGetTolerances(snes, &field_atol, &field_rtol, nullptr, nullptr, nullptr));
  for (auto& sort : kinetic_particles_)
    sort->set_field_tolerances(field_atol, field_rtol);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::init_diagnostics()
{
  PetscFunctionBeginUser;
  diagnostics_.emplace_back(std::make_unique<ConvergenceHistory>(*this));
  diagnostics_.emplace_back(std::make_unique<EnergyConservation>(*this));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::prepare_particles()
{
  PetscFunctionBeginUser;
  PetscCall(drift_kinetic::Simulation::prepare_particles());
  for (auto& sort : kinetic_particles_)
    PetscCall(sort->prepare_storage());
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Each sort is created by its "model", drift-kinetic by default.
PetscErrorCode Simulation::init_particle_sorts()
{
  PetscFunctionBeginUser;
  PetscCall(init_particles(
    [&](const Configuration::json_t& info, const SortParameters& params)
    {
      PetscFunctionBeginUser;
      const std::string model = info.value("model", "drift_kinetic");

      PetscCheck(model == "kinetic" || model == "drift_kinetic", PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "Unknown particles model \"%s\", expected \"kinetic\" or \"drift_kinetic\"", model.c_str());

      if (model == "drift_kinetic") {
        PetscCall(add_drift_kinetic_sort(info, params));
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      auto sort = std::make_shared<Particles>(*this, params);
      set_push_tolerances(*sort, info);
      PetscCall(sort->initialize());
      kinetic_particles_.emplace_back(sort);
      interfaces::Simulation::particles_.emplace_back(sort);
      LOG("  {} are described by the kinetic model", params.sort_name);
      PetscFunctionReturn(PETSC_SUCCESS);
    }));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::form_current()
{
  PetscFunctionBeginUser;
  // Guiding centers: zeroes `J`, `M` and moves `E_hk`, `B_hk` to locals.
  PetscCall(drift_kinetic::Simulation::form_current());

  PetscCall(DMDAVecGetArrayRead(da, E_loc, &E_arr));
  PetscCall(DMDAVecGetArrayRead(da, B_loc, &B_arr));

  for (auto& sort : kinetic_particles_) {
    PetscCall(VecSet(sort->J, 0));
    PetscCall(VecSet(sort->J_loc, 0));

    sort->E_arr = E_arr;
    sort->B_arr = B_arr;
    PetscCall(sort->form_iteration());
    PetscCall(VecAXPY(J, 1, sort->J));

    LOG("Push \"{}\": avg it={}", sort->parameters.sort_name, sort->get_average_iteration_number());
  }

  PetscCall(DMDAVecRestoreArrayRead(da, E_loc, &E_arr));
  PetscCall(DMDAVecRestoreArrayRead(da, B_loc, &B_arr));
  PetscFunctionReturn(PETSC_SUCCESS);
}

}  // namespace hybrid_drift_kinetic
