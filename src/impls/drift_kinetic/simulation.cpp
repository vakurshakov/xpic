#include "simulation.h"

#include "src/utils/configuration.h"
#include "src/utils/profiler.h"
#include "src/utils/utils.h"

namespace drift_kinetic {

static constexpr PetscReal atol = 1e-13;
static constexpr PetscReal rtol = 1e-13;
static constexpr PetscReal stol = 0;
static constexpr PetscReal divtol = PETSC_DETERMINE;
static constexpr PetscInt maxit = 1000;
static constexpr PetscInt maxf = PETSC_UNLIMITED;

PetscErrorCode Simulation::initialize_implementation()
{
  PetscFunctionBeginUser;
  PetscCall(Profiler::register_stage("Form current", &stage_form_current));
  PetscCall(Profiler::register_stage("Form function", &stage_form_function));

  PetscCall(SNESCreate(PETSC_COMM_WORLD, &snes));
  PetscCall(SNESSetType(snes, SNESNGMRES));
  // PetscCall(SNESSetType(snes, SNESANDERSON));
  // Defaults are overridden by "FieldSolver", and both by the command line.
  PetscReal snes_atol = atol, snes_rtol = rtol;
  PetscInt snes_maxit = maxit;
  if (auto it = CONFIG().json.find("FieldSolver"); it != CONFIG().json.end()) {
    snes_atol = it->value("atol", snes_atol);
    snes_rtol = it->value("rtol", snes_rtol);
    snes_maxit = it->value("maxit", snes_maxit);
  }
  PetscCall(
    SNESSetTolerances(snes, snes_atol, snes_rtol, stol, snes_maxit, maxf));
  PetscCall(SNESSetDivergenceTolerance(snes, divtol));
  PetscCall(SNESSetFunction(snes, NULL, Simulation::form_iteration, this));
  PetscCall(SNESSetFromOptions(snes));

  PetscCall(DMCreateGlobalVector(da, &M));
  PetscCall(DMCreateGlobalVector(da, &E_hk));
  PetscCall(DMCreateGlobalVector(da, &B_hk));
  PetscCall(DMCreateGlobalVector(da, &Bn1));
  PetscCall(DMCreateLocalVector(da, &Bn0_loc));
  PetscCall(DMCreateLocalVector(da, &Bn1_loc));

  Region region{
    .dim = 4,
    .dof = 6,
    .start = Vector4I(0, 0, 0, 0),
    .size = Vector4I(geom_nx, geom_ny, geom_nz, 6),
  };
  PetscCall(World::create_local_dm(da, region, PETSC_COMM_WORLD, &da_EB));
  PetscCall(DMCreateGlobalVector(da_EB, &sol));
  if (evolve_fields)
    PetscCall(VecDuplicate(sol, &last_push_fields));

  PetscCall(init_particle_sorts());

  const Configuration::json_t& json = CONFIG().json;

  bool is_gc_coord = false;
  bool is_fail_any_push = false;
  bool substepping = false;
  PetscInt max_depth = 4;

  if (auto it = json.find("DriftKineticPush"); it != json.end()) {
    is_gc_coord = it->value("coord_is_gc", false);
    is_fail_any_push = it->value("fail_on_any_push_nonconvergence", false);
    substepping = it->value("substepping", false);
    max_depth = it->value("max_substep_depth", 4);
    fail_on_accepted_push_nonconvergence =
      it->value("fail_on_accepted_push_nonconvergence", false);
  }

  PetscCheck(max_depth >= 0 && max_depth <= 30, PETSC_COMM_WORLD,
    PETSC_ERR_ARG_OUTOFRANGE, "max_substep_depth must be between 0 and 30");
  PetscReal field_atol, field_rtol;
  PetscCall(SNESGetTolerances(snes, &field_atol, &field_rtol, nullptr, nullptr, nullptr));

  for (auto& sort : particles_) {
    sort->set_field_tolerances(field_atol, field_rtol);
    sort->set_substepping(substepping, max_depth);
    sort->set_coord_is_gc(is_gc_coord);
    sort->set_fail_on_any_push_nonconvergence(is_fail_any_push);
  }

  LOG("  Additional settings for drift_kinetic:");
  LOG("    Use gyro-centers to set coordinates (coord_is_gc): {}", is_gc_coord);
  LOG("    Terminate on particles non-convergence (fail_on_any_push_nonconvergence): {}", is_fail_any_push);

  LOG("    Substepping: {}, max depth: {}, fail on accepted push nonconvergence: {}",
    substepping, max_depth, fail_on_accepted_push_nonconvergence);

  PetscCall(init_diagnostics());

  // The field iteration is preconditioned by the linearized Maxwell equations
  // with the mass matrix of the particles.
  if (MassMatrix::requested()) {
    PetscCall(mass_matrix.initialize(da, world, matM));
    PetscCall(mass_matrix.set_preconditioner(snes, this, form_preconditioned_step));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::init_diagnostics()
{
  PetscFunctionBeginUser;
  diagnostics_.emplace_back(std::make_unique<ConvergenceHistory>(*this));
  diagnostics_.emplace_back(std::make_unique<EnergyConservation>(*this));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::init_particle_sorts()
{
  PetscFunctionBeginUser;
  PetscCall(init_particles(
    [&](const Configuration::json_t& info, const SortParameters& params)
    {
      return add_drift_kinetic_sort(info, params);
    }));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::add_drift_kinetic_sort(
  const Configuration::json_t& info, const SortParameters& params)
{
  PetscFunctionBeginUser;
  auto sort = std::make_shared<Particles>(*this, params);
  set_push_tolerances(*sort, info);
  PetscCall(sort->initialize());
  particles_.emplace_back(sort);
  interfaces::Simulation::particles_.emplace_back(sort);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::finalize()
{
  PetscFunctionBeginUser;
  PetscCall(mass_matrix.finalize());
  PetscCall(interfaces::Simulation::finalize());

  PetscCall(VecDestroy(&M));
  PetscCall(VecDestroy(&E_hk));
  PetscCall(VecDestroy(&B_hk));
  PetscCall(VecDestroy(&Bn1));
  PetscCall(VecDestroy(&Bn0_loc));
  PetscCall(VecDestroy(&Bn1_loc));

  PetscCall(SNESDestroy(&snes));
  PetscCall(VecDestroy(&sol));
  PetscCall(VecDestroy(&last_push_fields));
  PetscCall(DMDestroy(&da_EB));

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::timestep_implementation(PetscInt t)
{
  PetscFunctionBeginUser;
  PetscCall(prepare_particles());

  if (!evolve_fields) {
    PetscCall(VecCopy(E, E_hk));
    PetscCall(VecCopy(B, B_hk));
    PetscCall(form_current());
    PetscCall(accept_push(t));
  }
  else {
    /// @note Solution is initialized with guess before it is passed into `SNESSolve()`.
    /// The simplest choice is: (E^{n+1/2, k=0}, B^{n+1/2, k=0}) = (E^{n}, B^{n}).
    PetscCall(to_snes(E, B, sol));

    PetscCall(SNESSolve(snes, NULL, sol));
    PetscCall(SNESGetIterationNumber(snes, &snes_iteration_number));

    LOG("SNESSolve() has finished, SNESConvergedReasonView():");
    PetscCall(SNESConvergedReasonView(snes, PETSC_VIEWER_STDOUT_WORLD));

    SNESConvergedReason reason;
    PetscCall(SNESGetConvergedReason(snes, &reason));
    PetscCheck(reason >= 0, PETSC_COMM_WORLD, PETSC_ERR_NOT_CONVERGED,
      "SNESSolve has not converged, reason: %s", SNESConvergedReasons[reason]);

    PetscCall(SNESGetSolution(snes, &sol));
    PetscCall(from_snes(sol, E_hk, B_hk));

    // `SNESNGMRES` may return a point other than the last pushed one,
    // then the particles and sources are made consistent with it.
    PetscBool is_last;
    PetscCall(VecEqual(sol, last_push_fields, &is_last));

    if (!is_last) {
      LOG("The returned solution is not the last pushed point, pushing again");
      PetscCall(form_current());
    }

    PetscCall(accept_push(t));
    PetscCall(VecAXPBY(E, 2, -1, E_hk));
    PetscCall(VecAXPBY(B, 2, -1, B_hk));
  }

  for (auto& sort : interfaces::Simulation::particles_)
    PetscCall(sort->update_cells());
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::prepare_particles()
{
  PetscFunctionBeginUser;
  for (auto& sort : particles_)
    PetscCall(sort->prepare_storage());
  mass_matrix_is_current = false;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// SNES callback: advances particles, collects sources, evaluates residuals.
PetscErrorCode Simulation::form_iteration(SNES, Vec vx, Vec vf, void* ctx)
{
  PetscFunctionBeginUser;
  auto* simulation = (Simulation*)ctx;
  PetscCall(simulation->from_snes(vx, simulation->E_hk, simulation->B_hk));
  PetscCall(simulation->form_current());
  PetscCall(simulation->form_function(vf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::form_current()
{
  PetscFunctionBeginUser;
  PetscCall(Profiler::push_stage(stage_form_current));
  push_evaluation++;
  if (evolve_fields)
    PetscCall(to_snes(E_hk, B_hk, last_push_fields));
  PetscCall(VecSet(J, 0));
  PetscCall(VecSet(M, 0));

  for (auto& sort : particles_) {
    PetscCall(VecSet(sort->J, 0));
    PetscCall(VecSet(sort->M, 0));
    PetscCall(VecSet(sort->J_loc, 0));
    PetscCall(VecSet(sort->M_loc, 0));
  }

  PetscCall(VecCopy(B_hk, Bn1));
  PetscCall(VecAXPBY(Bn1, -1, 2, B));

  PetscCall(DMGlobalToLocal(da, E_hk, INSERT_VALUES, E_loc));
  PetscCall(DMGlobalToLocal(da, B_hk, INSERT_VALUES, B_loc));
  PetscCall(DMGlobalToLocal(da, B,   INSERT_VALUES, Bn0_loc));
  PetscCall(DMGlobalToLocal(da, Bn1, INSERT_VALUES, Bn1_loc));

  PetscCall(DMDAVecGetArrayRead(da, E_loc, &E_arr));
  PetscCall(DMDAVecGetArrayRead(da, B_loc, &B_arr));
  PetscCall(DMDAVecGetArrayRead(da, Bn0_loc, &Bn0_arr));
  PetscCall(DMDAVecGetArrayRead(da, Bn1_loc, &Bn1_arr));

  Particles* failed_sort = nullptr;
  for (auto& sort : particles_) {
    sort->E_arr = E_arr;
    sort->B_arr = B_arr;
    sort->Bn0_arr = Bn0_arr;
    sort->Bn1_arr = Bn1_arr;
    PetscCall(sort->form_iteration());
    PetscCall(VecAXPY(J, 1, sort->J));
    PetscCall(VecAXPY(M, 1, sort->M));

    const auto& stats = sort->get_push_stats();
    LOG("Push \"{}\": avg it={}, max it={}, retries={}, leaf failures={}, max leaf FRk={: .4e}, max leaf FVk={: .4e}, eval={}, particles={}, root failures={}, failed particles={}, leaves={}, depth={}, iterations={}",
      sort->parameters.sort_name,
      sort->get_average_iteration_number(),
      sort->get_max_iteration_number(),
      sort->get_push_retries(),
      sort->get_push_leaf_failures(),
      sort->get_max_push_leaf_residue_r(),
      sort->get_max_push_leaf_residue_v(),
      push_evaluation, stats.particles,
      stats.root_failures, stats.failed_particles, stats.leaves, stats.depth, stats.iteration_sum);

    if (failed_sort == nullptr &&  //
      sort->get_fail_on_any_push_nonconvergence() &&
      sort->get_push_leaf_failures() > 0) {
      failed_sort = sort.get();
      break;
    }
  }

  PetscCall(VecDot(M, B, &a_MB0));

  PetscCall(DMDAVecRestoreArrayRead(da, E_loc, &E_arr));
  PetscCall(DMDAVecRestoreArrayRead(da, B_loc, &B_arr));
  PetscCall(DMDAVecRestoreArrayRead(da, Bn0_loc, &Bn0_arr));
  PetscCall(DMDAVecRestoreArrayRead(da, Bn1_loc, &Bn1_arr));

  PetscCall(Profiler::pop_stage(stage_form_current));

  PetscCheck(failed_sort == nullptr, PETSC_COMM_WORLD, PETSC_ERR_NOT_CONVERGED,
    "DK Push terminal non-convergence for sort %s: leaf_failures=%d, max FRk=%g, max FVk=%g",
    failed_sort->parameters.sort_name.c_str(),
    failed_sort->get_push_leaf_failures(),
    failed_sort->get_max_push_leaf_residue_r(),
    failed_sort->get_max_push_leaf_residue_v());
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::accept_push(PetscInt step)
{
  PetscFunctionBeginUser;
  PetscInt failures = 0;
  for (const auto& sort : particles_)
    failures += sort->get_push_stats().failed_particles;
  LOG("DKFinal step={} eval={} failed_particles={}", step, push_evaluation, failures);
  PetscCheck(!fail_on_accepted_push_nonconvergence || failures == 0,
    PETSC_COMM_WORLD, PETSC_ERR_NOT_CONVERGED,
    "Final particle push has %d non-converged particles at step %d",
    (int)failures, (int)step);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::form_function(Vec vf)
{
  PetscFunctionBeginUser;
  PetscCall(Profiler::push_stage(stage_form_function));
  Vec E_f, B_f;
  PetscCall(DMGetGlobalVector(da, &E_f));
  PetscCall(DMGetGlobalVector(da, &B_f));

  // F(E) = (E^{n+1/2,k} - E^{n}) + (0.5 * dt) * (J^{n+1/2,k} - rot(B^{n+1/2,k} - M^{n+1/2,k}))
  PetscCall(VecWAXPY(rB, -1, M, B_hk));
  PetscCall(MatMult(rotB, rB, rE));
  PetscCall(VecWAXPY(E_f, -1, E, E_hk));
  PetscCall(VecAXPY(E_f, +0.5 * dt, J));
  PetscCall(VecAXPY(E_f, -0.5 * dt, rE));

  // F(B) = (B^{n+1/2,k} - B^{n}) + (0.5 * dt) * rot(E^{n+1/2,k})
  PetscCall(VecWAXPY(B_f, -1, B, B_hk));
  PetscCall(MatMult(rotE, E_hk, rE));
  PetscCall(VecAXPY(B_f, +0.5 * dt, rE));

  PetscCall(to_snes(E_f, B_f, vf));
  PetscCall(DMRestoreGlobalVector(da, &E_f));
  PetscCall(DMRestoreGlobalVector(da, &B_f));
  PetscCall(Profiler::pop_stage(stage_form_function));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::from_snes(Vec v, Vec vE, Vec vB)
{
  PetscFunctionBeginUser;
  const PetscReal**** arr_v;
  PetscCall(DMDAVecGetArrayWrite(da, vE, &E_arr));
  PetscCall(DMDAVecGetArrayWrite(da, vB, &B_arr));
  PetscCall(DMDAVecGetArrayDOFRead(da_EB, v, &arr_v));

#pragma omp parallel for simd
  for (PetscInt g = 0; g < world.size.elements_product(); ++g) {
    PetscInt x = world.start[X] + g % world.size[X];
    PetscInt y = world.start[Y] + (g / world.size[X]) % world.size[Y];
    PetscInt z = world.start[Z] + (g / world.size[X]) / world.size[Y];

    E_arr[z][y][x][X] = arr_v[z][y][x][0];
    E_arr[z][y][x][Y] = arr_v[z][y][x][1];
    E_arr[z][y][x][Z] = arr_v[z][y][x][2];

    B_arr[z][y][x][X] = arr_v[z][y][x][3];
    B_arr[z][y][x][Y] = arr_v[z][y][x][4];
    B_arr[z][y][x][Z] = arr_v[z][y][x][5];
  }

  PetscCall(DMDAVecRestoreArrayDOFRead(da_EB, v, &arr_v));
  PetscCall(DMDAVecRestoreArrayWrite(da, vE, &E_arr));
  PetscCall(DMDAVecRestoreArrayWrite(da, vB, &B_arr));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Simulation::to_snes(Vec vE, Vec vB, Vec v)
{
  PetscFunctionBeginUser;
  PetscReal**** arr_v;
  PetscCall(DMDAVecGetArrayRead(da, vE, &E_arr));
  PetscCall(DMDAVecGetArrayRead(da, vB, &B_arr));
  PetscCall(DMDAVecGetArrayDOFWrite(da_EB, v, &arr_v));

#pragma omp parallel for simd
  for (PetscInt g = 0; g < world.size.elements_product(); ++g) {
    PetscInt x = world.start[X] + g % world.size[X];
    PetscInt y = world.start[Y] + (g / world.size[X]) % world.size[Y];
    PetscInt z = world.start[Z] + (g / world.size[X]) / world.size[Y];
    arr_v[z][y][x][0] = E_arr[z][y][x][X];
    arr_v[z][y][x][1] = E_arr[z][y][x][Y];
    arr_v[z][y][x][2] = E_arr[z][y][x][Z];

    arr_v[z][y][x][3] = B_arr[z][y][x][X];
    arr_v[z][y][x][4] = B_arr[z][y][x][Y];
    arr_v[z][y][x][5] = B_arr[z][y][x][Z];
  }

  PetscCall(DMDAVecRestoreArrayDOFWrite(da_EB, v, &arr_v));
  PetscCall(DMDAVecRestoreArrayRead(da, vE, &E_arr));
  PetscCall(DMDAVecRestoreArrayRead(da, vB, &B_arr));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Shell solve of `npc`: one preconditioned step x <- x + dx, where dx solves
// the linearized equations F(x) + F'(x) dx = 0 with F' replaced by
// P = (matM + L in E, rot in B). On entry the function of `npc` holds F(x),
// set by `SNESNGMRES` or the quasi-Newton solve of `MassMatrix`; on exit it
// holds the exact F of the new x, which `SNESNGMRES` takes as F(x^M).
PetscErrorCode Simulation::form_preconditioned_step(SNES npc, Vec vx)
{
  PetscFunctionBeginUser;
  Simulation* simulation;
  PetscCall(SNESShellGetContext(npc, &simulation));
  Simulation& s = *simulation;

  Vec vf, F_E, F_B, rhs, dE;
  PetscCall(SNESGetFunction(npc, &vf, nullptr, nullptr));
  PetscCall(DMGetGlobalVector(s.da, &F_E));
  PetscCall(DMGetGlobalVector(s.da, &F_B));
  PetscCall(DMGetGlobalVector(s.da, &rhs));
  PetscCall(DMGetGlobalVector(s.da, &dE));

  PetscCall(s.from_snes(vx, s.E_hk, s.B_hk));
  PetscCall(s.from_snes(vf, F_E, F_B));

  // L at the step midpoints with the tensors of the last push.
  if (!s.mass_matrix_is_current || s.mass_matrix.forms_every_iteration()) {
    PetscCall(s.mass_matrix.form(s.interfaces::Simulation::particles_));
    s.mass_matrix_is_current = true;

    if (s.mass_matrix.checks_response()) {
      // The current J + rot M of F(E).
      auto form_current = [&]
      {
        PetscFunctionBeginUser;
        PetscCall(s.form_current());
        PetscCall(MatMultAdd(s.rotB, s.M, s.J, s.J));
        PetscFunctionReturn(PETSC_SUCCESS);
      };
      PetscCall(s.mass_matrix.check_response(s.E_hk, s.J, form_current));
    }
  }

  // (I + dt^2/4 rotB rotE + L) dE = -F(E) - dt/2 rotB F(B)
  PetscCall(MatMult(s.rotB, F_B, rhs));
  PetscCall(VecScale(rhs, -0.5 * dt));
  PetscCall(VecAXPY(rhs, -1, F_E));

  PetscCall(s.mass_matrix.solve(rhs, dE));

  // dB = -F(B) - dt/2 rotE dE
  PetscCall(VecAXPY(s.E_hk, 1, dE));
  PetscCall(MatMult(s.rotE, dE, s.rE));
  PetscCall(VecAXPY(s.B_hk, -1, F_B));
  PetscCall(VecAXPY(s.B_hk, -0.5 * dt, s.rE));
  PetscCall(s.to_snes(s.E_hk, s.B_hk, vx));

  PetscCall(DMRestoreGlobalVector(s.da, &F_E));
  PetscCall(DMRestoreGlobalVector(s.da, &F_B));
  PetscCall(DMRestoreGlobalVector(s.da, &rhs));
  PetscCall(DMRestoreGlobalVector(s.da, &dE));

  PetscCall(SNESComputeFunction(npc, vx, vf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

}  // namespace drift_kinetic
