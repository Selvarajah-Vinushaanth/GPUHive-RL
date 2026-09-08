"""gpuhive.cli -- one command for every stage of the project.

The subcommands map onto the milestones of Sec. 4.3:

    gpuhive doctor          what this machine can actually do
    gpuhive characterise    M3: measure theta_i(T), bandwidths, overheads
    gpuhive calibrate       M4: fit the cost model and report its error
    gpuhive train           M5-M7: the three-stage training pipeline
    gpuhive run             M9: submit a task through the runtime
    gpuhive explain         why the runtime decides what it decides
    gpuhive evaluate        M10: the baseline comparison and Table 4
    gpuhive ablate          the ablation study of Sec. 3.9.3
    gpuhive transfer        the transfer experiments of Sec. 3.9.3
    gpuhive security-audit  security validation coverage (Table 4)
    gpuhive codegen         generate, scan and compile for one configuration
    gpuhive cache           inspect the compiled-code cache
    gpuhive policy          inspect a trained policy artefact

Every command defaults to something that works with no GPU, no API key and no
configuration, and says clearly when it is using a simulated machine or a
modelled number rather than a measurement.
"""

from gpuhive.cli.main import main, build_parser

__all__ = ["main", "build_parser"]
