"""Single-threaded perspective-correct CPU rasterizer for offline expansion.

The small C kernel is compiled into the experiment directory, never into the
source tree. It needs the system C compiler and has no runtime dependencies
beyond libc. The historical dataset renderer remains unchanged.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
from pathlib import Path

import numpy as np

SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stddef.h>
void raster(const double *v, const int64_t *faces, int64_t nf,
            int w, int h, double fx, double fy, double cx, double cy,
            double near_z, double *depth, int64_t *ids) {
    for (int i=0; i<w*h; ++i) {depth[i]=INFINITY; ids[i]=-1;}
    for (int64_t f=0; f<nf; ++f) {
        const double *a=v+3*faces[3*f], *b=v+3*faces[3*f+1],
                     *c=v+3*faces[3*f+2];
        if (a[2]<=near_z || b[2]<=near_z || c[2]<=near_z) continue;
        double ux=b[0]-a[0], uy=b[1]-a[1], uz=b[2]-a[2];
        double vx=c[0]-a[0], vy=c[1]-a[1], vz=c[2]-a[2];
        if ((uy*vz-uz*vy)*a[0]+(uz*vx-ux*vz)*a[1]
                +(ux*vy-uy*vx)*a[2]>=0) continue;
        double ax=a[0]/a[2]*fx+cx, ay=a[1]/a[2]*fy+cy;
        double bx=b[0]/b[2]*fx+cx, by=b[1]/b[2]*fy+cy;
        double dx=c[0]/c[2]*fx+cx, dy=c[1]/c[2]*fy+cy;
        double lo_x=fmin(ax,fmin(bx,dx)), hi_x=fmax(ax,fmax(bx,dx));
        double lo_y=fmin(ay,fmin(by,dy)), hi_y=fmax(ay,fmax(by,dy));
        if (hi_x<0 || lo_x>w-1 || hi_y<0 || lo_y>h-1) continue;
        int x0=(int)fmax(0,floor(lo_x)), x1=(int)fmin(w-1,ceil(hi_x));
        int y0=(int)fmax(0,floor(lo_y)), y1=(int)fmin(h-1,ceil(hi_y));
        double det=(by-dy)*(ax-dx)+(dx-bx)*(ay-dy);
        if (fabs(det)<1e-12) continue;
        for (int y=y0; y<=y1; ++y) for (int x=x0; x<=x1; ++x) {
            double p=((by-dy)*(x-dx)+(dx-bx)*(y-dy))/det;
            double q=((dy-ay)*(x-dx)+(ax-dx)*(y-dy))/det;
            double r=1-p-q;
            if (p < -1e-6 || q < -1e-6 || r < -1e-6) continue;
            double z=1.0/(p/a[2]+q/b[2]+r/c[2]);
            size_t i=(size_t)y*w+x;
            if (z<depth[i]) {depth[i]=z; ids[i]=f;}
        }
    }
}
"""
_LIBRARIES = {}


def build_renderer(directory):
    """Compile the pinned kernel once and return its absolute library path."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()[:16]
    source = directory / f"raster_{digest}.c"
    library = directory / f"raster_{digest}.so"
    if not library.is_file():
        source.write_text(SOURCE, encoding="utf-8")
        result = subprocess.run(
            [
                "cc",
                "-O3",
                "-std=c99",
                "-shared",
                "-fPIC",
                str(source),
                "-lm",
                "-o",
                str(library),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        (directory / "build.log").write_text(
            " ".join(result.args) + "\n" + result.stdout + result.stderr,
            encoding="utf-8",
        )
    return str(library)


def rasterize(mesh, camera, library_path, near_m=0.03):
    """Return ideal optical depth and face ids, with perspective interpolation."""
    library = _LIBRARIES.get(library_path)
    if library is None:
        library = ctypes.CDLL(library_path)
        float_pointer = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        int_pointer = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
        library.raster.argtypes = [
            float_pointer,
            int_pointer,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            *([ctypes.c_double] * 5),
            float_pointer,
            int_pointer,
        ]
        library.raster.restype = None
        _LIBRARIES[library_path] = library
    vertices = np.ascontiguousarray(
        (mesh.vertices - camera.position_m) @ camera.rotation, dtype=np.float64
    )
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    depth = np.empty((camera.height, camera.width), dtype=np.float64)
    ids = np.empty(depth.shape, dtype=np.int64)
    library.raster(
        vertices,
        faces,
        len(faces),
        camera.width,
        camera.height,
        camera.fx,
        camera.fy,
        camera.cx,
        camera.cy,
        near_m,
        depth,
        ids,
    )
    surface = np.isfinite(depth)
    return {
        "depth_m": np.where(surface, depth, np.nan),
        "face_index": ids,
        "surface": surface,
    }
