# Magia-SDK documentation

| Page | Content |
|---|---|
| [Setup](setup.md) | Python environment, compilers and ISAs, other tools, MAGIA checkout, environment script, GVSoC. |
| [Usage](usage.md) | The `make` targets, what to rebuild when a parameter changes, every option, known limitations. |
| [Verilator](verilator.md) | Building and running the Verilator model: model paths, options, outputs, pass/fail, hung runs. |
| [Writing tests](writing-tests.md) | The test folders and how to add a test. |
| [Spatz](spatz.md) | Offloading to Spatz: the CMake flow and the RTL hazards to avoid. |
| [Programming models](programming-models.md) | mglib, mgc, the software (AMO) barriers and the FlooNoC narrow collectives. |
| [Profiling](profiling.md) | Cycle counters and GVSoC Perfetto traces. |
| [Deployment](deployment.md) | Deploying a neural network with Deeploy. |
| [Contributing](contributing.md) | Repository layout, code style, GVSoC regression, CI. |

The API reference is generated with Doxygen: `make docs`, then open `docs/html/index.html`.
