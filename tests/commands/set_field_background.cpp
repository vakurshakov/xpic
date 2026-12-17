#include "src/commands/set_field.h"

#include "src/utils/world.h"

static constexpr char help[] =
  "Testing the background B0 built by SetField: a uniform field U followed\n"
  "by the coils field C gives B = U + C, and B0 must be U + C as well.\n";

static PetscErrorCode check(const char* name, Vec vec, Vec expected)
{
  PetscFunctionBeginUser;
  Vec diff;
  PetscReal norm;
  PetscCall(VecDuplicate(vec, &diff));
  PetscCall(VecWAXPY(diff, -1, expected, vec));
  PetscCall(VecNorm(diff, NORM_INFINITY, &norm));
  PetscCall(VecDestroy(&diff));

  PetscCheck(norm < 1e-12, PETSC_COMM_WORLD, PETSC_ERR_USER,
    "%s: max |%s - (U + C)| = %g", name, name, norm);

  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char** argv)
{
  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, nullptr, help));

  World::set_geometry(9.0, 9.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);

  World world;
  PetscCall(world.initialize());

  Vec B, B0, expected;
  PetscCall(DMCreateGlobalVector(world.da, &B));
  PetscCall(VecDuplicate(B, &B0));
  PetscCall(VecDuplicate(B, &expected));

  const Vector3R value{0.1, 0.2, 1.0};
  const std::vector<SetCoilsField::Coil> coils{{4.0, 2.0, 1.0}};

  PetscCall(VecSet(B, 0));
  PetscCall(VecSet(B0, 0));
  PetscCall(SetField(B, B0, yee_B, SetUniformField{value}).execute(0));
  PetscCall(SetField(B, B0, yee_B, SetCoilsField(std::vector(coils))).execute(0));

  PetscCall(VecSet(expected, 0));
  PetscCall(SetUniformField{value}(expected, yee_B));
  PetscCall(SetCoilsField(std::vector(coils))(expected, yee_B));

  PetscCall(check("B", B, expected));
  PetscCall(check("B0", B0, expected));

  PetscCall(VecDestroy(&B));
  PetscCall(VecDestroy(&B0));
  PetscCall(VecDestroy(&expected));
  PetscCall(world.finalize());

  PetscCall(PetscFinalize());
  PetscFunctionReturn(PETSC_SUCCESS);
}
