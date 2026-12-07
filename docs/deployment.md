# Deployment

On top of the single-kernel tests, the SDK can deploy a **whole neural network** with
[Deeploy](https://github.com/pulp-platform/Deeploy): Deeploy parses the network graph and, node by
node, emits a C call to a MAGIA kernel. See [`deployment/README.md`](../deployment/README.md) for the
details, the operator list and how to add an operator.

- **`make deploy_with_spatz test=<name>/<fmt>/<arch> platform=<gvsoc|rtl|verilator> tiles=<N>`**: the
  **CV32 + Spatz** path. Runs `deployment/generate_with_spatz.py` to generate the network C code (into
  `tests/spatz_on_magia/deeploy_<name>_<fmt>_<arch>/`, with the per-operator Spatz kernels embedded),
  builds it (always with `compiler=GCC_MULTILIB` and `pulp_cores=0`) and runs it. This is the path
  used for the reference networks (ResNet, BERT, EfficientNet, tiny-ViT, YOLOv8n).
- **`make deploy test=<name> platform=<gvsoc|rtl|verilator> tiles=<N>`**: the **CV32-host-only** path.
  Runs `deployment/generate.py` and runs the network on the CV32 host, without offloading to an
  accelerator.

The `enable_node_profiling=1` and `layer_depth=<N>` options control the per-node profiling and how
the nodes are grouped into layers (see [Usage](usage.md#gvsoc-and-profiling)).

Example:

```sh
make deploy_with_spatz test=yolo-reduced/fp16/spatz platform=gvsoc tiles=2
```
