#ifndef SRC_ALGORITHMS_CRANK_NICOLSON_PUSH_H
#define SRC_ALGORITHMS_CRANK_NICOLSON_PUSH_H

#include "src/interfaces/particles.h"
#include "src/interfaces/point.h"

class CrankNicolsonPush {
public:
  CrankNicolsonPush() = default;
  CrankNicolsonPush(PetscReal qm);

  /// @brief Sets numerical tolerances controlling iterative process.
  void set_tolerances(PetscReal atol, PetscReal rtol, PetscInt maxit);

  /// @brief Sets charge to mass ratio, assumed to be constant during the iteration.
  void set_qm(PetscReal qm);

  /// @brief Once `process()` is complete, this will return the number of nonlinear iterations used.
  PetscInt get_iteration_number() const;

  /// @brief Used during the internal iteration process to obtain
  /// fields acting on particle at time-centered coordinate.
  using SetFields =
    std::function<void(const Vector3R&, const Vector3R&, Vector3R&, Vector3R&)>;

  void set_fields_callback(SetFields&& callback);

  // using ConvergenceTest;

  /// @brief Nonlinear move of point `pn` by timestep shift `dt`.
  /// @warning `pn` and `p0` cannot be the same as `pn` will be updated.
  void process(PetscReal dt, Point& pn, const Point& p0);

private:
  PetscInt it = 0;
  PetscInt maxit = 30;
  PetscReal atol = 1e-7;
  PetscReal rtol = 1e-7;

  PetscReal qm = 0;

  SetFields set_fields;
  Vector3R E_p;
  Vector3R B_p;
};

/// @brief Adds dt/2 q_p dvh/dE of the Crank-Nicolson step dt in the field `B`
/// for the frozen position, as `DriftKineticPush::add_response()` does. As in
/// `ecsim`, vh = matB (v^n + alpha E) / (1 + b^2), alpha = dt/2 qm,
/// b = alpha B, matB u = u + u x b + (u, b) b.
/// @todo Move into `CrankNicolsonPush::add_response()`, as in
/// `DriftKineticPush`, once `eccapfim` pushes with `CrankNicolsonPush`.
void add_crank_nicolson_response(const Vector3R& B, PetscReal qm, PetscReal dt,
  PetscReal q_p, PetscReal T[3][3]);

#endif  // SRC_ALGORITHMS_CRANK_NICOLSON_PUSH_H
