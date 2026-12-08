Stand-ins for packages that model repos import at module level but that
our inference path never (or rarely) calls. They let PartCrafter and TripoSR run from the
plain PyTorch wheels without a CUDA toolkit to compile anything. `char3d.meshgen` adds this
folder to `sys.path` only when the real package is not installed, so a real build always wins.

* `torch_cluster.fps`: PartCrafter imports it for the VAE *encoder* (training only).
* `torchmcubes.marching_cubes`: TripoSR's mesh extraction; done here with scikit-image on the CPU.
* `pymeshlab`: Hunyuan3D-2's shape package imports its post-processors at import time; there is
  no pymeshlab wheel for CPython 3.13, and we don't call them.
