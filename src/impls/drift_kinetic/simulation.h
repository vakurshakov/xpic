#ifndef SRC_DRIFT_KINETIC_SIMULATION_H
#define SRC_DRIFT_KINETIC_SIMULATION_H

#include <petscsnes.h>

#include "src/interfaces/simulation.h"
#include "src/algorithms/mass_matrix.h"
#include "src/impls/drift_kinetic/diagnostic.h"
#include "src/impls/drift_kinetic/particles.h"
#include "src/utils/configuration.h"

namespace drift_kinetic {

/// @brief Couples guiding-center motion to electromagnetic fields.
class Simulation : public interfaces::Simulation {
public:
  Simulation() = default;
  PetscErrorCode finalize() override;

  std::vector<std::shared_ptr<drift_kinetic::Particles>> particles_;

  Vec M;  // Total magnetization.

protected:
  PetscErrorCode initialize_implementation() override;
  PetscErrorCode timestep_implementation(PetscInt t) override;

  /// @brief Creates the sorts from "Particles", all are drift-kinetic.
  virtual PetscErrorCode init_particle_sorts();

  /// @brief Creates, initializes and registers one drift-kinetic sort.
  PetscErrorCode add_drift_kinetic_sort(
    const Configuration::json_t& info, const SortParameters& params);

  /// @brief Applies `"push": {"atol", "rtol"}` of the sort `info`, if present.
  template<class Sort>
  static void set_push_tolerances(Sort& sort, const Configuration::json_t& info)
  {
    if (auto push = info.find("push"); push != info.end())
      sort.set_push_tolerances(push->at("atol"), push->at("rtol"));
  }

  /// @brief Registers the model diagnostics.
  virtual PetscErrorCode init_diagnostics();

  /// @brief Copies the current particles into the previous layer.
  virtual PetscErrorCode prepare_particles();

  static PetscErrorCode form_iteration(SNES snes, Vec vx, Vec vf, void* ctx);

  /// @brief Pushes all sorts in `E_hk`, `B_hk` and collects `J`, `M`.
  virtual PetscErrorCode form_current();
  PetscErrorCode accept_push(PetscInt step);
  PetscErrorCode form_function(Vec vf);

  PetscErrorCode from_snes(Vec v, Vec vE, Vec vB);
  PetscErrorCode to_snes(Vec vE, Vec vB, Vec v);

  static PetscErrorCode form_preconditioned_step(SNES npc, Vec vx);

  Vec B_hk;  // Midpoint magnetic field iterate.
  Vec E_hk;  // Midpoint electric field iterate.

  Vec Bn0_loc;  // Previous magnetic field with ghost cells.
  Arr Bn0_arr;  // Previous magnetic field array.

  Vec Bn1;      // Predicted next magnetic field.
  Vec Bn1_loc;  // Predicted magnetic field with ghost cells.
  Arr Bn1_arr;  // Predicted magnetic field array.

  DM da_EB;  // Combined electric and magnetic field grid.

  Vec last_push_fields = nullptr;
  PetscInt push_evaluation = 0;
  bool fail_on_accepted_push_nonconvergence = false;  // Accepted push only.

  Vec sol;                             // Combined field solution.
  SNES snes;                           // Nonlinear field solver.
  PetscInt snes_iteration_number = 0;  // Last field iteration count.

  // Profiler handles
  PetscInt stage_form_current;
  PetscInt stage_form_function;

  PetscReal a_MB0 = 0;  // (M * B) at the particle push, for `EnergyConservation`.

  MassMatrix mass_matrix;               // Shell right preconditioner of `snes`.
  bool mass_matrix_is_current = false;  // L is formed at this time step.

  friend class EnergyConservation;
  friend class ConvergenceHistory;
};

}  // namespace drift_kinetic

#endif  // SRC_DRIFT_KINETIC_SIMULATION_H
