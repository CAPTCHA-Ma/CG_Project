import argparse

from .core import Backend, Controller, Simulation, SPHERE_LEVELS, SUBSTEPS
from .demo import Demo


def launch(simulation: Simulation, backend: Backend):
    backend.run(Controller(simulation))


def main():
    parser = argparse.ArgumentParser(description="Interactive VBD soft-body viewer")
    parser.add_argument("--demo", action="store_true", help="run the old shape-matching demo")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sphere-faces", type=int, choices=tuple(SPHERE_LEVELS),
                        help="triangles per built-in sphere (CUDA: 320, CPU: 80)")
    parser.add_argument("--batch-mode", choices=("reference", "batch", "fused"),
                        help="CUDA multi-body solve: individual, merged, or merged with fused contacts (default)")
    parser.add_argument("--proxy-model", choices=("adaptive", "legacy"), default="adaptive")
    parser.add_argument("--sphere-friction", type=float, default=0.,
                        help="inter-body Coulomb coefficient (default: frictionless)")
    parser.add_argument("--sphere-eps", type=float, default=0.15,
                        help="sphere friction regularization speed")
    parser.add_argument("--mesh", help="role 1 mesh_data.npz (lifted if it intersects the floor)")
    parser.add_argument("--obstacle", help="static role 1 mesh archive with embedded SDF")
    parser.add_argument("--iterations", type=int,
                        help="fix VBD sweeps per substep (default: automatic)")
    parser.add_argument("--substeps", type=int, choices=SUBSTEPS,
                        help="fix collision substeps per frame (default: automatic)")
    args = parser.parse_args()
    if args.sphere_faces and (args.mesh or args.demo):
        parser.error("--sphere-faces requires built-in VBD spheres")
    faces = args.sphere_faces or (320 if args.backend == "cuda" else 80)
    if args.batch_mode is None:
        args.batch_mode = "fused" if args.backend == "cuda" else "reference"
    if args.batch_mode != "reference" and args.backend != "cuda":
        parser.error("--batch-mode batch/fused requires --backend cuda")
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.demo and (args.mesh or args.obstacle or args.backend != "cpu" or args.substeps):
        parser.error("--demo cannot load meshes, set VBD substeps or use CUDA")

    from .polyscope_backend import PolyscopeBackend

    if args.demo:
        simulation = Demo()
    else:
        from .physics import VBDSimulation

        simulation = VBDSimulation(args.mesh, backend=args.backend, iterations=args.iterations,
                                   subdivisions=SPHERE_LEVELS[faces], substeps=args.substeps,
                                   obstacle=args.obstacle, proxy_model=args.proxy_model,
                                   sphere_friction=args.sphere_friction, sphere_eps=args.sphere_eps,
                                   batch_mode=args.batch_mode)
    launch(simulation, PolyscopeBackend())


if __name__ == "__main__":
    main()
