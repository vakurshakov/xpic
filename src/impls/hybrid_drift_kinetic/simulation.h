#ifndef SRC_IMPLS_HYBRID_DRIFT_KINETIC_SIMULATION_H
#define SRC_IMPLS_HYBRID_DRIFT_KINETIC_SIMULATION_H

#include "src/impls/drift_kinetic/simulation.h"
#include "src/impls/hybrid_drift_kinetic/particles.h"

namespace hybrid_drift_kinetic {

/// @brief Hybrid model: sorts with `"model": "kinetic"` follow the full
/// Vlasov equation, the rest are drift-kinetic guiding centers. Both are
/// coupled to the fields by the same implicit (E, B) iteration.
class Simulation : public drift_kinetic::Simulation {
public:
  Simulation() = default;

  std::vector<std::shared_ptr<Particles>> kinetic_particles_;

protected:
  PetscErrorCode initialize_implementation() override;
  PetscErrorCode prepare_particles() override;
  PetscErrorCode form_current() override;

  PetscErrorCode init_particle_sorts() override;
  PetscErrorCode init_diagnostics() override;

  friend class EnergyConservation;
};

}  // namespace hybrid_drift_kinetic

#endif  // SRC_IMPLS_HYBRID_DRIFT_KINETIC_SIMULATION_H
