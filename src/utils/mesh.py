from dolfin import *
import meshio
import pyvista as pv


def read_mesh(mesh_file, get_pvmesh=False):
    if mesh_file[-4:] == '.inp':
        mesh = meshio.read(mesh_file)
        mesh_file = mesh_file.replace(".inp", ".xdmf")
        mesh.write(mesh_file)

    mesh = Mesh()
    with XDMFFile(mesh_file) as meshfile:
        meshfile.read(mesh)

    if get_pvmesh:
        pv_mesh = pv.wrap(meshio.read(mesh_file))
        return mesh, pv_mesh
    else:
        return mesh


def scale_mesh(mesh: Mesh, r_o: float, r_i: float, thickness: float) -> Mesh:
    r_L = r_o - r_i
    coords = mesh.coordinates()
    r_max = coords[:, 0].max()
    t_max = coords[:, 1].max()

    coords[:, 0] = coords[:, 0] / r_max * r_L + r_i
    coords[:, 1] = coords[:, 1] / t_max * thickness

    return mesh


def get_boundary(mesh):
    r1 = mesh.coordinates()[:, 0].min()
    r2 = mesh.coordinates()[:, 0].max()
    h1 = mesh.coordinates()[:, 1].min()
    h2 = mesh.coordinates()[:, 1].max()

    def bound_left(x):
        return near(x[0], r1)

    def bound_right(x):
        return near(x[0], r2)

    def bound_bot(x):
        return near(x[1], h1)

    def bound_top(x):
        return near(x[1], h2)

    return bound_left, bound_right, bound_bot, bound_top


def as_3D_tensor(X):
    return as_tensor([[X[0], 0, X[3]],
                      [0, X[1], 0],
                      [X[3], 0, X[2]]])
