#!/usr/bin/env python3
"""Visor 3D de una nube de palpado (.ply o .csv).

Uso:
    ros2 run palpado_ur ver_nube ~/palpado_datos/palpado_XXXX.ply
    ros2 run palpado_ur ver_nube archivo.ply --malla    # superficie interpolada

Usa Open3D si está instalado (pip install open3d); si no, matplotlib.
"""

import argparse
import csv
import sys

import numpy as np

from palpado_ur.utilidades import leer_ply


def cargar(ruta):
    if ruta.lower().endswith('.ply'):
        return leer_ply(ruta)
    pts = []
    with open(ruta) as f:
        for fila in csv.DictReader(f):
            if fila.get('contacto') == '1':
                pts.append([float(fila['x']), float(fila['y']), float(fila['z'])])
    return np.array(pts).reshape(-1, 3)


def ver_open3d(p, malla):
    import open3d as o3d
    nube = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
    z = p[:, 2]
    t = (z - z.min()) / max(np.ptp(z), 1e-9)
    nube.colors = o3d.utility.Vector3dVector(np.c_[t, 0.3 * np.ones_like(t), 1 - t])
    geoms = [nube, o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.02,
                                                                     origin=p.mean(axis=0))]
    if malla and len(p) >= 4:
        import matplotlib.tri as mtri
        tri = mtri.Triangulation(p[:, 0], p[:, 1])  # superficie 2.5D (vista desde arriba)
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(p),
                                      o3d.utility.Vector3iVector(tri.triangles))
        m.compute_vertex_normals()
        m.paint_uniform_color([0.7, 0.7, 0.7])
        geoms.append(m)
    o3d.visualization.draw_geometries(geoms, window_name='Nube de palpado')


def ver_matplotlib(p, malla):
    import matplotlib.pyplot as plt
    fig = plt.figure('Nube de palpado')
    ax = fig.add_subplot(projection='3d')
    mm = p * 1000.0
    if malla and len(p) >= 4:
        ax.plot_trisurf(mm[:, 0], mm[:, 1], mm[:, 2], cmap='viridis', alpha=0.6,
                        linewidth=0.2, edgecolor='k')
    ax.scatter(mm[:, 0], mm[:, 1], mm[:, 2], c=mm[:, 2], cmap='viridis', s=12)
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')
    ax.set_zlabel('z [mm]')
    rango = (mm.max(axis=0) - mm.min(axis=0)).max() / 2
    centro = (mm.max(axis=0) + mm.min(axis=0)) / 2
    for f, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centro):
        f(c - rango, c + rango)
    plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('archivo')
    ap.add_argument('--malla', action='store_true', help='dibujar superficie triangulada')
    ap.add_argument('--matplotlib', action='store_true', help='forzar matplotlib')
    a = ap.parse_args([x for x in sys.argv[1:] if not x.startswith('--ros-args')])
    p = cargar(a.archivo)
    print(f'{len(p)} puntos. Rango en z: {p[:, 2].min()*1000:.1f} .. '
          f'{p[:, 2].max()*1000:.1f} mm')
    if not a.matplotlib:
        try:
            ver_open3d(p, a.malla)
            return
        except ImportError:
            print('Open3D no está instalado; uso matplotlib.')
    ver_matplotlib(p, a.malla)


if __name__ == '__main__':
    main()
