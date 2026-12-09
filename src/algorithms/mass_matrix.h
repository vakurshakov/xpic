#ifndef SRC_ALGORITHMS_MASS_MATRIX_H
#define SRC_ALGORITHMS_MASS_MATRIX_H

#include <petscsnes.h>

#include "src/interfaces/particles.h"

/// @brief Mass matrix L = sum_p W(r_p) R_p W(r_p)^T, the response dt/2 dJ/dE
/// of the particles for frozen trajectories, and the solver of the linearized
/// Maxwell equations (matM + L) dE = rhs. As in ECsim, L is stored by nodes:
/// each node of the component c1 keeps the 3x3 blocks M^{c1 c2}_{g, g + d}
/// over the offsets d to the nodes coupled by one particle.
/// @todo `box` (local cells + 3) and the index mapping assume periodic
/// boundaries on all axes, non-periodic ones (PEC, open) need their own
/// boundary slots. The sparsity pattern is fixed to `mm_node` values per
/// node, so empty cells (vacuum) pass explicit zeros to PETSc.
class MassMatrix {
public:
  /// @brief `"FieldSolver": {"preconditioner": {"name": "mass_matrix"}}`,
  /// then the particles store their tensors R as the attribute `"response"`.
  static bool requested();

  /// @brief Reads the other options of `"preconditioner"`, the inner solver
  /// is also set by `-npc_ksp_*` and `-npc_pc_*`. The default ILU(0) shifts
  /// the non-positive pivots.
  PetscErrorCode initialize(DM da, const World& world, Mat matM);

  /// @brief Sets `step(npc, x)` with the `context` as the shell right
  /// preconditioner of `snes`. With `"quasi_newton"`, `snes` becomes a shell
  /// that only repeats these steps.
  PetscErrorCode set_preconditioner(
    SNES snes, void* context, PetscErrorCode (*step)(SNES, Vec));

  PetscErrorCode finalize();

  /// @brief Forms L from the particles of `sorts` at the midpoints of their
  /// steps, (r_prev + r) / 2, with the tensors R = dt/2 dJ_p/dE stored in
  /// `"response"` by the last push, and sets matM + L as the operator of the
  /// solver.
  PetscErrorCode form(
    const std::vector<std::shared_ptr<interfaces::Particles>>& sorts);

  /// @brief Marks L as outdated, called at the start of a time step.
  void invalidate();

  /// @brief L is outdated, or `"every_iteration"` forms it at every call.
  bool needs_form() const;

  PetscErrorCode solve(Vec rhs, Vec dE);

  /// @brief Compares L v with the response dt/2 (J(E + eps v) - J(E)) / eps
  /// for a random v, `form_current()` sets `J` from `E`.
  PetscErrorCode check_response(
    Vec E, Vec J, const std::function<PetscErrorCode()>& form_current);

  bool checks_response() const;

  /// @brief |L v - dt/2 dJ| / |dt/2 dJ| of the last `check_response()`.
  PetscReal get_response_error() const;

private:
  PetscErrorCode fill_matrix_indices(PetscInt* coo_i, PetscInt* coo_j);

  void decompose_mass_matrix(const Vector3I& vg, const Vector3R& r,
    const PetscReal R[3][3], PetscReal* cell_matrix);

  void add_cell_matrix(const Vector3I& vg, PetscReal* cell_matrix);

  bool every_iteration = false;
  bool check = false;
  bool quasi_newton = false;
  bool is_current = false;       // L is formed at this time step.
  PetscReal response_error = 0;  // Of the last `check_response()`.

  // Profiler events
  PetscInt event_decompose;
  PetscInt event_assemble;
  PetscInt event_solve;

  DM da;
  const World* world;
  Vector3I box;                  // Nodes touched by the local cells.
  Mat matA = nullptr;            // matM + L, the pattern of matM is a subset.
  Mat matM = nullptr;            // I + dt^2/4 rotB rotE, not owned.
  KSP ksp = nullptr;             // Solver of matA dE = rhs.
  std::vector<PetscReal> coo_v;  // Values of L, blocks by nodes of `box`.
};

#endif  // SRC_ALGORITHMS_MASS_MATRIX_H
