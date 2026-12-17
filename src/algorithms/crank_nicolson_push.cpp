#include "crank_nicolson_push.h"

CrankNicolsonPush::CrankNicolsonPush(PetscReal qm)
  : qm(qm)
{
}

void CrankNicolsonPush::set_tolerances(
  PetscReal atol, PetscReal rtol, PetscInt maxit)
{
  this->atol = atol;
  this->rtol = rtol;
  this->maxit = maxit;
}

void CrankNicolsonPush::set_qm(PetscReal qm)
{
  this->qm = qm;
}

PetscInt CrankNicolsonPush::get_iteration_number() const
{
  return it;
}

void CrankNicolsonPush::set_fields_callback(SetFields&& callback)
{
  this->set_fields = std::move(callback);
}

void CrankNicolsonPush::process(PetscReal dt, Point& pn, const Point& p0)
{
  PetscAssertAbort((bool)set_fields, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "CrankNicolsonPush::set_fields have to be specified");

  Vector3R vh = 0.5 * (pn.p + p0.p);
  pn.r = p0.r + dt * vh;

  set_fields(pn.r, p0.r, E_p, B_p);

  auto calc_residue = [&]
  {
    return ((pn.p - p0.p) - dt * qm * (E_p + vh.cross(B_p))).length();
  };

  const PetscReal r0 = calc_residue();
  PetscReal rn = 0;

  const PetscReal alpha = 0.5 * dt * qm;
  Vector3R a, b, w;

  for (it = 0; it < maxit; ++it) {
    a = alpha * E_p;
    b = alpha * B_p;

    w = p0.p + a;
    vh = (w + w.cross(b) + b * w.dot(b)) / (1.0 + b.squared());

    pn.r = p0.r + dt * vh;
    pn.p = 2.0 * vh - p0.p;

    rn = calc_residue();

    if (rn < atol + rtol * r0)
      return;

    set_fields(pn.r, p0.r, E_p, B_p);
  }

  PetscCheckAbort(rn >= atol + rtol * r0, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "CrankNicolsonPush::process() nonlinear iterations diverged with norm %e!", rn);
}

void add_crank_nicolson_response(const Vector3R& B, PetscReal qm, PetscReal dt,
  PetscReal q_p, PetscReal R[3][3])
{
  const PetscReal alpha = 0.5 * dt * qm;
  const Vector3R b = alpha * B;
  const PetscReal A_p = 0.5 * dt * q_p * alpha / (1 + b.squared());

  const PetscReal matB[3][3]{
    {1 + b[X] * b[X], +b[Z] + b[X] * b[Y], -b[Y] + b[X] * b[Z]},
    {-b[Z] + b[Y] * b[X], 1 + b[Y] * b[Y], +b[X] + b[Y] * b[Z]},
    {+b[Y] + b[Z] * b[X], -b[X] + b[Z] * b[Y], 1 + b[Z] * b[Z]},
  };

  for (PetscInt c1 = 0; c1 < 3; c1++) {
    for (PetscInt c2 = 0; c2 < 3; c2++)
      R[c1][c2] += A_p * matB[c1][c2];
  }
}
