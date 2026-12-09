#include "mass_matrix.h"

#include "src/utils/configuration.h"
#include "src/utils/profiler.h"
#include "src/utils/utils.h"

namespace {

// Slots of the cell g start at the node g-1 along each axis. The component c
// of E is interpolated with S1 along c (3 half-integer slots, 2 nonzero) and
// with S2 across c (4 integer slots, 3 nonzero), so one particle couples a
// node of c1 to the nodes of c2 at the offsets [mm_lo(c1, a), mm_hi(c2, a)].
constexpr PetscInt mm_axis_slots = 4;       // Nodes g-1..g+2 of the cell g.
constexpr PetscInt mm_nonzero = 2 * 3 * 3;  // Nonzero slots of a component.

constexpr PetscInt mm_lo(PetscInt c1, PetscInt a)
{
  return c1 == a ? -1 : -2;
}

constexpr PetscInt mm_hi(PetscInt c2, PetscInt a)
{
  return c2 == a ? 1 : 2;
}

constexpr PetscInt mm_width(PetscInt c1, PetscInt c2, PetscInt a)
{
  return mm_hi(c2, a) - mm_lo(c1, a) + 1;
}

// Pairs (c1, c2) of the components, the blocks of the row of a node.
constexpr PetscInt mm_pairs = 3 * 3;

// Start of the block (c1, c2) in the row of a node, `mm_node` values per node.
constexpr std::array<PetscInt, mm_pairs + 1> mm_start = []
{
  std::array<PetscInt, mm_pairs + 1> start{};
  for (PetscInt p = 0; p < mm_pairs; p++) {
    const PetscInt c1 = p / 3, c2 = p % 3;
    start[p + 1] = start[p] +
      mm_width(c1, c2, X) * mm_width(c1, c2, Y) * mm_width(c1, c2, Z);
  }
  return start;
}();

constexpr PetscInt mm_node = mm_start[mm_pairs];

// Slots of the component c in a cell along the axis a, from the node g - 1:
// S1 on the half-integer nodes along c, S2 on the integer nodes across it.
constexpr PetscInt mm_slots(PetscInt c, PetscInt a)
{
  return c == a ? mm_axis_slots - 1 : mm_axis_slots;
}

constexpr PetscInt mm_component_slots = (mm_axis_slots - 1) * POW2(mm_axis_slots);
constexpr PetscInt mm_cell_slots = 3 * mm_component_slots;

// Index of the slot `i` of the component c among the slots of all three.
PetscInt mm_slot_index(PetscInt c, const Vector3I& i)
{
  return c * mm_component_slots +
    (i[Z] * mm_slots(c, Y) + i[Y]) * mm_slots(c, X) + i[X];
}

PetscInt mm_index(PetscInt c1, PetscInt c2, const Vector3I& d)
{
  return mm_start[c1 * 3 + c2] +
    ((d[Z] - mm_lo(c1, Z)) * mm_width(c1, c2, Y) + (d[Y] - mm_lo(c1, Y))) *
    mm_width(c1, c2, X) +
    (d[X] - mm_lo(c1, X));
}

// `"FieldSolver": {"preconditioner": {...}}`, empty if absent.
Configuration::json_t get_preconditioner_config()
{
  const Configuration::json_t& json = CONFIG().json;
  auto solver = json.find("FieldSolver");
  if (solver == json.end())
    return Configuration::json_t::object();
  return solver->value("preconditioner", Configuration::json_t::object());
}

// Shell solve of the outer `snes` with `"quasi_newton"`: repeats the steps of
// `npc` without acceleration, one evaluation of F per iteration, and tests the
// convergence of `snes` on the full F.
PetscErrorCode solve_quasi_newton(SNES snes, Vec x)
{
  PetscFunctionBeginUser;
  SNES npc;
  Vec f;
  PetscReal fnorm;
  SNESConvergedReason reason;
  PetscCall(SNESGetNPC(snes, &npc));
  PetscCall(SNESGetFunction(snes, &f, nullptr, nullptr));

  // `SNESSolve_Shell()` sets the reason before the call.
  PetscCall(SNESSetConvergedReason(snes, SNES_CONVERGED_ITERATING));
  PetscCall(SNESComputeFunction(snes, x, f));
  PetscCall(VecNorm(f, NORM_2, &fnorm));

  for (PetscInt it = 0;; it++) {
    PetscCall(SNESSetIterationNumber(snes, it));
    PetscCall(SNESMonitor(snes, it, fnorm));
    PetscCall(SNESConverged(snes, it, 0, 0, fnorm));
    PetscCall(SNESGetConvergedReason(snes, &reason));
    if (reason != SNES_CONVERGED_ITERATING)
      break;

    PetscCall(SNESSetInitialFunction(npc, f));
    PetscCall(SNESSolve(npc, nullptr, x));
    PetscCall(SNESGetNPCFunction(snes, f, &fnorm));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

}  // namespace

bool MassMatrix::requested()
{
  static const bool is_requested = []
  {
    const std::string name = get_preconditioner_config().value("name", "none");

    PetscCheckAbort(name == "none" || name == "mass_matrix", PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
      "Unknown \"FieldSolver\": {\"preconditioner\": {\"name\": \"%s\"}}, expected \"none\" or \"mass_matrix\"", name.c_str());

    return name == "mass_matrix";
  }();
  return is_requested;
}

PetscErrorCode MassMatrix::initialize(DM da, const World& world, Mat matM)
{
  PetscFunctionBeginUser;
  const Configuration::json_t config = get_preconditioner_config();
  every_iteration = config.value("every_iteration", false);
  check = config.value("check", false);
  quasi_newton = config.value("quasi_newton", false);
  PetscReal ksp_rtol = config.value("rtol", 1e-3);
  PetscInt ksp_maxit = config.value("maxit", 1000);

  PetscCall(Profiler::register_event("mm_decompose", &event_decompose));
  PetscCall(Profiler::register_event("mm_assemble", &event_assemble));
  PetscCall(Profiler::register_event("mm_solve", &event_solve));

  this->da = da;
  this->world = &world;
  this->matM = matM;
  box = world.size + Vector3I(mm_axis_slots - 1);
  const PetscInt size = box.elements_product() * mm_node;
  std::vector<PetscInt> coo_i(size), coo_j(size);

  PetscReal memory[2]{
    (PetscReal)size * 2 * sizeof(PetscInt) / 1e9,
    (PetscReal)size * sizeof(PetscReal) / 1e9,
  };
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, memory, 2, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD));
  LOG("  Mass matrix space for indices: {:4.3f} GB, values: {:4.3f} GB", memory[0], memory[1]);

  PetscCall(fill_matrix_indices(coo_i.data(), coo_j.data()));
  coo_v.resize(size);
  PetscCall(DMCreateMatrix(da, &matA));
  PetscCall(MatSetPreallocationCOOLocal(matA, size, coo_i.data(), coo_j.data()));

  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOptionsPrefix(ksp, "npc_"));
  PetscCall(KSPSetType(ksp, KSPGMRES));

  // ILU(0) of matA breaks down at c dt / dx >> 1 unless the non-positive
  // pivots are shifted, in parallel it factors the blocks of block Jacobi.
  // The type is set, so that the options of the factorization are read.
  PetscMPIInt procs;
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &procs));
  PC pc;
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCSetType(pc, procs == 1 ? PCILU : PCBJACOBI));
  const char* shift = procs == 1 ? "-npc_pc_factor_shift_type"
                                 : "-npc_sub_pc_factor_shift_type";
  PetscBool shift_set;
  PetscCall(PetscOptionsHasName(nullptr, nullptr, shift, &shift_set));
  if (!shift_set)
    PetscCall(PetscOptionsSetValue(nullptr, shift, "positive_definite"));

  PetscCall(KSPSetTolerances(ksp, ksp_rtol, PETSC_CURRENT, PETSC_CURRENT, ksp_maxit));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPGetTolerances(ksp, &ksp_rtol, nullptr, nullptr, &ksp_maxit));

  LOG("  Field preconditioner: mass_matrix");
  LOG("    every iteration: {}", every_iteration);
  LOG("    check:           {}", check);
  LOG("    quasi-Newton:    {}", quasi_newton);
  LOG("    KSP rtol:        {:.1e}", ksp_rtol);
  LOG("    KSP maxit:       {}", ksp_maxit);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode MassMatrix::set_preconditioner(
  SNES snes, void* context, PetscErrorCode (*step)(SNES, Vec))
{
  PetscFunctionBeginUser;
  if (quasi_newton) {
    PetscCall(SNESSetType(snes, SNESSHELL));
    PetscCall(SNESShellSetSolve(snes, solve_quasi_newton));
  }

  SNES npc;
  PetscCall(SNESGetNPC(snes, &npc));
  PetscCall(SNESSetType(npc, SNESSHELL));
  PetscCall(SNESShellSetContext(npc, context));
  PetscCall(SNESShellSetSolve(npc, step));
  PetscCall(SNESSetNPCSide(snes, PC_RIGHT));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode MassMatrix::finalize()
{
  PetscFunctionBeginUser;
  PetscCall(KSPDestroy(&ksp));
  PetscCall(MatDestroy(&matA));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode MassMatrix::form(
  const std::vector<std::shared_ptr<interfaces::Particles>>& sorts)
{
  PetscFunctionBeginUser;
  PetscCall(Profiler::push_event(event_decompose));
  std::fill(coo_v.begin(), coo_v.end(), 0);

  std::vector<ParticleStorage::Attributes> arrays(sorts.size());
  for (std::size_t s = 0; s < sorts.size(); s++) {
    PetscCall(sorts[s]->storage.get_attribute(arrays[s], "r"));
    PetscCall(sorts[s]->storage.get_attribute(arrays[s], "r_prev"));
    PetscCall(sorts[s]->storage.get_attribute(arrays[s], "response"));
  }

  const World& w = *world;

  // The cell g sums its particles into `cell_matrix`, then adds it atomically
  // to the rows of its nodes, which the neighbouring cells share.
#pragma omp parallel
  {
    std::vector<PetscReal> cell_matrix(POW2(mm_cell_slots));

#pragma omp for schedule(dynamic)
    for (PetscInt m = 0; m < w.size.elements_product(); m++) {
      const Vector3I vl{
        m % w.size[X],
        (m / w.size[X]) % w.size[Y],
        (m / w.size[X]) / w.size[Y],
      };
      const Vector3I vg = w.start + vl;
      const PetscInt g = w.s_g(REP3_A(vl));

      bool empty = true;
      for (std::size_t s = 0; s < sorts.size(); s++) {
        const auto& offsets = sorts[s]->storage.cell_offsets();
        const PetscReal* r = arrays[s]["r"];
        const PetscReal* r_prev = arrays[s]["r_prev"];
        const PetscReal* response = arrays[s]["response"];

        for (PetscInt i = offsets[g]; i < offsets[g + 1]; i++) {
          // The nearest image of `r`, which is wrapped by the periodic
          // boundary during the iterations.
          const Vector3R r0(r_prev + 3 * i);
          Vector3R d = Vector3R(r + 3 * i) - r0;
          for (Axis a : {X, Y, Z})
            d[a] -= Geom[a] * std::round(d[a] / Geom[a]);

          decompose_mass_matrix(vg, r0 + 0.5 * d,
            reinterpret_cast<const PetscReal(*)[3]>(response + 9 * i),
            cell_matrix.data());
          empty = false;
        }
      }
      if (!empty)
        add_cell_matrix(vg, cell_matrix.data());
    }
  }

  for (std::size_t s = 0; s < sorts.size(); s++)
    PetscCall(sorts[s]->storage.restore_attributes(arrays[s]));
  PetscCall(Profiler::pop_event(event_decompose));

  PetscCall(Profiler::push_event(event_assemble));
  // L couples the nodes further than rotB rotE does, so the values of L
  // overwrite all the entries of `matA` and matM is added to them.
  PetscCall(MatSetValuesCOO(matA, coo_v.data(), INSERT_VALUES));
  PetscCall(MatAXPY(matA, 1, matM, SUBSET_NONZERO_PATTERN));
  PetscCall(KSPSetOperators(ksp, matA, matA));
  PetscCall(Profiler::pop_event(event_assemble));
  is_current = true;
  PetscFunctionReturn(PETSC_SUCCESS);
}

void MassMatrix::invalidate()
{
  is_current = false;
}

bool MassMatrix::needs_form() const
{
  return !is_current || every_iteration;
}

PetscErrorCode MassMatrix::solve(Vec rhs, Vec dE)
{
  PetscFunctionBeginUser;
  KSPConvergedReason reason;
  PetscInt it;
  PetscCall(Profiler::push_event(event_solve));
  PetscCall(VecSet(dE, 0));
  PetscCall(KSPSolve(ksp, rhs, dE));
  PetscCall(Profiler::pop_event(event_solve));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCall(KSPGetIterationNumber(ksp, &it));

  // GMRES does not increase the residual, so the step at the iteration limit
  // is an inexact but valid preconditioner, other failures are errors.
  PetscCheck(reason >= 0 || reason == KSP_DIVERGED_ITS, PETSC_COMM_WORLD, PETSC_ERR_NOT_CONVERGED,
    "Preconditioner KSPSolve has failed, reason: %s", KSPConvergedReasons[reason]);

  LOG("Field preconditioner: KSP it={}, reason: {}", it, KSPConvergedReasons[reason]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode MassMatrix::check_response(
  Vec E, Vec J, const std::function<PetscErrorCode()>& form_current)
{
  PetscFunctionBeginUser;
  Vec v, J0, Lv;
  PetscCall(DMGetGlobalVector(da, &v));
  PetscCall(DMGetGlobalVector(da, &J0));
  PetscCall(DMGetGlobalVector(da, &Lv));

  PetscRandom random;
  PetscCall(PetscRandomCreate(PETSC_COMM_WORLD, &random));
  PetscCall(PetscRandomSetInterval(random, -1, 1));
  PetscCall(VecSetRandom(v, random));
  PetscCall(PetscRandomDestroy(&random));

  // dt/2 (J(E + eps v) - J(E)) / eps
  const PetscReal eps = 1e-7;
  PetscCall(form_current());
  PetscCall(VecCopy(J, J0));
  PetscCall(VecAXPY(E, eps, v));
  PetscCall(form_current());
  PetscCall(VecAXPY(E, -eps, v));
  PetscCall(VecAYPX(J0, -1, J));
  PetscCall(VecScale(J0, 0.5 * dt / eps));

  // L v = matA v - matM v
  PetscCall(MatMult(matM, v, Lv));
  PetscCall(VecScale(Lv, -1));
  PetscCall(MatMultAdd(matA, v, Lv, Lv));

  PetscReal norm_dJ, norm_diff;
  PetscCall(VecNorm(J0, NORM_2, &norm_dJ));
  PetscCall(VecAXPY(Lv, -1, J0));
  PetscCall(VecNorm(Lv, NORM_2, &norm_diff));
  response_error = norm_diff / norm_dJ;
  LOG("Mass matrix check: |dt/2 dJ| = {:.4e}, |L v - dt/2 dJ| / |dt/2 dJ| = {:.4e}", norm_dJ, response_error);

  PetscCall(DMRestoreGlobalVector(da, &v));
  PetscCall(DMRestoreGlobalVector(da, &J0));
  PetscCall(DMRestoreGlobalVector(da, &Lv));
  PetscFunctionReturn(PETSC_SUCCESS);
}

bool MassMatrix::checks_response() const
{
  return check;
}

PetscReal MassMatrix::get_response_error() const
{
  return response_error;
}

PetscErrorCode MassMatrix::fill_matrix_indices(PetscInt* coo_i, PetscInt* coo_j)
{
  PetscFunctionBeginUser;
  const World& w = *world;
  const PetscInt dims[4]{REP3_AP(w.gsize), 3};
  const PetscInt start[4]{REP3_AP(w.gstart), 0};

  // Ghosted local index of `da`, -1 outside of the ghosted region, these
  // entries are dropped.
  auto remap_stencil = [&](const MatStencil& s)
  {
    auto in = (const PetscInt*)&s;
    PetscInt ind = 0;
    for (PetscInt j = 0; j < 4; j++) {
      const PetscInt l = in[j] - start[j];
      if (l < 0 || l >= dims[j])
        return (PetscInt)-1;
      ind = ind * dims[j] + l;
    }
    return ind;
  };

  // Nodes of `box` start at the node `start - 1`.
#pragma omp parallel for
  for (PetscInt g = 0; g < box.elements_product(); g++) {
    const Vector3I vg1{
      w.start[X] - 1 + g % box[X],
      w.start[Y] - 1 + (g / box[X]) % box[Y],
      w.start[Z] - 1 + (g / box[X]) / box[Y],
    };

    PetscInt* coo_ci = coo_i + g * mm_node;
    PetscInt* coo_cj = coo_j + g * mm_node;

    for (PetscInt c1 = 0; c1 < 3; c1++) {
      for (PetscInt c2 = 0; c2 < 3; c2++) {
        for (PetscInt dz = mm_lo(c1, Z); dz <= mm_hi(c2, Z); dz++) {
          for (PetscInt dy = mm_lo(c1, Y); dy <= mm_hi(c2, Y); dy++) {
            for (PetscInt dx = mm_lo(c1, X); dx <= mm_hi(c2, X); dx++) {
              const Vector3I d{dx, dy, dz};
              const Vector3I vg2 = vg1 + d;
              const PetscInt ind = mm_index(c1, c2, d);
              coo_ci[ind] = remap_stencil(MatStencil{REP3_AP(vg1), c1});
              coo_cj[ind] = remap_stencil(MatStencil{REP3_AP(vg2), c2});
            }
          }
        }
      }
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Adds the particle at `r` in the cell `vg` to `cell_matrix`, the couplings of
// the slots of this cell.
void MassMatrix::decompose_mass_matrix(const Vector3I& vg, const Vector3R& r,
  const PetscReal R[3][3], PetscReal* cell_matrix)
{
  // Staggered (S1) and nodal (S2) weights.
  PetscReal ws[3][mm_axis_slots - 1], wn[3][mm_axis_slots];
  for (Axis a : {X, Y, Z}) {
    // Position from the node g - 1, clamped into the cell g: the slots of
    // `cell_matrix` are the nodes of the cell, though the midpoint may leave
    // it during the iterations.
    const PetscReal x = std::clamp(r[a] / Dx[a] - vg[a], 0.0, 1.0 - 1e-12) + 1;
    for (PetscInt i = 0; i < mm_axis_slots - 1; i++)
      ws[a][i] = spline_of_1st_order(x - (i + 0.5));
    for (PetscInt i = 0; i < mm_axis_slots; i++)
      wn[a][i] = spline_of_2nd_order(x - i);
  }

  // Nonzero slots of each component and their weights.
  PetscInt nonzero[3] = {0, 0, 0};
  PetscInt slot_i[3][mm_nonzero];
  PetscReal slot_w[3][mm_nonzero];

  for (PetscInt c = 0; c < 3; c++) {
    auto weight = [&](PetscInt a, PetscInt i)
    {
      return a == c ? ws[a][i] : wn[a][i];
    };

    for (PetscInt k = 0; k < mm_slots(c, Z); k++) {
      for (PetscInt j = 0; j < mm_slots(c, Y); j++) {
        for (PetscInt i = 0; i < mm_slots(c, X); i++) {
          const PetscReal sc = weight(X, i) * weight(Y, j) * weight(Z, k);
          if (sc == 0)
            continue;
          slot_i[c][nonzero[c]] = mm_slot_index(c, {i, j, k});
          slot_w[c][nonzero[c]++] = sc;
        }
      }
    }
  }

  for (PetscInt c1 = 0; c1 < 3; c1++) {
    for (PetscInt n1 = 0; n1 < nonzero[c1]; n1++) {
      PetscReal* row = cell_matrix + slot_i[c1][n1] * mm_cell_slots;
      for (PetscInt c2 = 0; c2 < 3; c2++) {
        for (PetscInt n2 = 0; n2 < nonzero[c2]; n2++)
          row[slot_i[c2][n2]] += R[c1][c2] * slot_w[c1][n1] * slot_w[c2][n2];
      }
    }
  }
}

// Adds `cell_matrix` atomically to the rows of the nodes of the cell `vg` and
// zeroes it.
void MassMatrix::add_cell_matrix(const Vector3I& vg, PetscReal* cell_matrix)
{
  for (PetscInt c1 = 0; c1 < 3; c1++) {
    for (PetscInt k1 = 0; k1 < mm_slots(c1, Z); k1++) {
      for (PetscInt j1 = 0; j1 < mm_slots(c1, Y); j1++) {
        for (PetscInt i1 = 0; i1 < mm_slots(c1, X); i1++) {
          const Vector3I v1{i1, j1, k1};
          PetscReal* row = cell_matrix + mm_slot_index(c1, v1) * mm_cell_slots;

          // Node of the row in `box`, which starts at the node `start - 1`.
          const Vector3I vb = vg - world->start + v1;
          PetscReal* coo_cv = coo_v.data() +
            indexing::petsc_index(REP3_A(vb), 0, REP3_A(box), mm_node);

          // One particle couples only the slots within the offsets of
          // `mm_index()`, the others stay zero.
          for (PetscInt c2 = 0; c2 < 3; c2++) {
            for (PetscInt k2 = 0; k2 < mm_slots(c2, Z); k2++) {
              for (PetscInt j2 = 0; j2 < mm_slots(c2, Y); j2++) {
                for (PetscInt i2 = 0; i2 < mm_slots(c2, X); i2++) {
                  const Vector3I v2{i2, j2, k2};
                  PetscReal& value = row[mm_slot_index(c2, v2)];
                  if (value == 0)
                    continue;
#pragma omp atomic update
                  coo_cv[mm_index(c1, c2, v2 - v1)] += value;
                  value = 0;
                }
              }
            }
          }
        }
      }
    }
  }
}
