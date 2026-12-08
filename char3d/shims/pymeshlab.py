"""Import-only stand-in for ``pymeshlab`` (no wheel for CPython 3.13 yet).

``hy3dgen.shapegen`` imports its mesh post-processors (which use pymeshlab) at package
import; we don't call them (char3d cleans and decimates the mesh itself), so a stub lets
the shape pipeline import. Any real use raises."""


class _Missing:
    def __init__(self, *a, **k):
        raise ImportError("pymeshlab is not installed (char3d uses its own mesh cleanup)")


class MeshSet(_Missing):
    pass


class Mesh(_Missing):
    pass
