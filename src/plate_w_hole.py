from dolfin import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import block_diag

from utils import read_mesh, apply_BC_to_H, to_scipy_csr
from SD_problem import SD_problem

# ---------------------------------------------------------------------------
# Mesh & function spaces
# ---------------------------------------------------------------------------
mesh_file = "../mesh/plate1.inp"
mesh, _ = read_mesh(mesh_file, get_pvmesh=True)
x = SpatialCoordinate(mesh)
metadata = {"quadrature_degree": 1, "quadrature_scheme": "default"}
dxm = dx(metadata=metadata)

U = VectorFunctionSpace(mesh, "CG", 1)
P0 = FunctionSpace(mesh, "DG", 0)
V_strain = VectorFunctionSpace(mesh, "DG", 0, dim=6)

# ---------------------------------------------------------------------------
# Material properties
# ---------------------------------------------------------------------------
rho = 2780.
E = 72.4e9
nu = 0.33
yield_stress = 345e6
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))

# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------
def bot(x, on_boundary): return on_boundary and near(x[1], 0.0)
def left(x, on_boundary): return on_boundary and near(x[0], 0.0)
def back(x, on_boundary): return on_boundary and near(x[2], 0.0)

U_bc1 = DirichletBC(U.sub(1), 0.0, bot)
U_bc2 = DirichletBC(U.sub(0), 0.0, left)
U_bc3 = DirichletBC(U.sub(2), 0.0, back)
Mech_BC = [U_bc1, U_bc2, U_bc3]

# ---------------------------------------------------------------------------
# Load boundaries
# ---------------------------------------------------------------------------
boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
boundaries.set_all(0)

right = AutoSubDomain(lambda x: near(x[0], mesh.coordinates()[:, 0].max()))
right.mark(boundaries, 1)

top = AutoSubDomain(lambda x: near(x[1], mesh.coordinates()[:, 1].max()))
top.mark(boundaries, 2)

ds = Measure('ds', domain=mesh, subdomain_data=boundaries)

# ---------------------------------------------------------------------------
# Constitutive relations (3D)
# ---------------------------------------------------------------------------
def epsilon(u): return sym(grad(u))
def sigma(u): return lambda_ * div(u) * Identity(3) + 2 * mu * epsilon(u)

def output_stress(sig):
    return np.array([
        project(sig[0, 0], P0).vector(),
        project(sig[1, 1], P0).vector(),
        project(sig[2, 2], P0).vector(),
        project(sig[0, 1], P0).vector(),
        project(sig[0, 2], P0).vector(),
        project(sig[1, 2], P0).vector()
    ])

# ---------------------------------------------------------------------------
# Variational problem
# ---------------------------------------------------------------------------
du = TrialFunction(U)
v = TestFunction(U)
a = inner(sigma(du), epsilon(v)) * dx


def run_fem(p1_value, p2_value):
    p1 = Constant((p1_value, 0.0, 0.0))
    p2 = Constant((0.0, p2_value, 0.0))
    L = inner(p1, v) * ds(1) + inner(p2, v) * ds(2)
    u = Function(U, name="Total displacement")
    solve(a == L, u, Mech_BC)
    return output_stress(sigma(u))


def get_H():
    u_ = TrialFunction(U)
    v = TestFunction(V_strain)

    def eps_voigt(v):
        e = sym(grad(v))
        return as_vector([e[0, 0], e[1, 1], e[2, 2], e[0, 1], e[0, 2], e[1, 2]])

    B_form = inner(eps_voigt(u_), v) * dxm
    B = to_scipy_csr(assemble(B_form))
    H = B.T.tocsr()
    return apply_BC_to_H(H, Mech_BC)


# ---------------------------------------------------------------------------
# Shakedown analysis
# ---------------------------------------------------------------------------
def run(p1_list, p2_list):
    N_Gauss = 1
    Ni = 4
    Nj = mesh.cells().shape[0] * N_Gauss
    H = get_H()

    prob = SD_problem({'Ni': Ni, 'Nj': Nj, 'H': H}, '3D')
    Y = np.ones(Nj) * yield_stress
    prob.update_Q_matrix(Y)
    prob.update_A()

    r_list = []
    r_e_list = []

    for p1, p2 in zip(p1_list, p2_list):
        sig1 = run_fem(p1, 0)
        sig2 = run_fem(0, p2)
        sig3 = run_fem(p1, p2)
        sig4 = run_fem(0, 0)
        sig = np.vstack((sig1.flatten('F'), sig2.flatten('F'),
                         sig3.flatten('F'), sig4.flatten('F')))

        prob.update_c(sig)
        r_list.append(prob.optimize_r())
        r_e_list.append(prob.optimize_r_EL())

    return np.array(r_list), np.array(r_e_list)


def plot_results(p1_list, p2_list, r, r_e, save_path='plate_with_hole.pdf'):
    p1 = np.array(p1_list)
    p2 = np.array(p2_list)

    plt.figure()
    plt.plot(p1 / r_e / yield_stress, p2 / r_e / yield_stress, '-xb', label='Elastic limit')
    plt.plot(p1 / r / yield_stress, p2 / r / yield_stress, '-or', label='Shakedown limit')
    plt.xlabel('$P_1/\\sigma_Y$')
    plt.ylabel('$P_2/\\sigma_Y$')
    plt.axis('equal')
    plt.legend()
    plt.savefig(save_path)


if __name__ == "__main__":
    p1_list = [1e8, 1e8, 1e8, 0.5e8, 0.0]
    p2_list = [0.0, 0.5e8, 1e8, 1e8, 1e8]

    r, r_e = run(p1_list, p2_list)
    plot_results(p1_list, p2_list, r, r_e)
