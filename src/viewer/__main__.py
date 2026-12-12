from .core import Backend, Controller, Simulation
from .demo import Demo


def launch(simulation: Simulation, backend: Backend):
    backend.run(Controller(simulation))


if __name__ == "__main__":
    from .polyscope_backend import PolyscopeBackend

    launch(Demo(), PolyscopeBackend())
