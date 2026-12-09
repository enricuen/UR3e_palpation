"""Funciones auxiliares sin dependencias de ROS (se pueden probar sin robot)."""

import math

import numpy as np


def quat_a_matriz(x, y, z, w):
    """Cuaternión (x, y, z, w) -> matriz de rotación 3x3."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rejilla_serpentina(cx, cy, lado_x, lado_y, paso):
    """Puntos (x, y) de una rejilla centrada en (cx, cy), recorrida en zigzag
    para que el robot no vuelva al principio de cada fila."""
    nx = int(round(lado_x / paso)) + 1
    ny = int(round(lado_y / paso)) + 1
    xs = cx + (np.arange(nx) - (nx - 1) / 2.0) * paso
    ys = cy + (np.arange(ny) - (ny - 1) / 2.0) * paso
    puntos = []
    for j, y in enumerate(ys):
        fila = xs if j % 2 == 0 else xs[::-1]
        puntos.extend((float(x), float(y)) for x in fila)
    return puntos


def tiempos_trapecio(n, longitud, vel, acel):
    """Tiempos de paso para n puntos equiespaciados a lo largo de 'longitud'
    con un perfil de velocidad trapezoidal (o triangular si no da tiempo
    a llegar a 'vel'). Devuelve un array de n tiempos, el primero = 0."""
    if n < 2 or longitud <= 0:
        return np.zeros(max(n, 0))
    t_acc = vel / acel
    s_acc = 0.5 * acel * t_acc ** 2
    v_pico = vel
    if 2 * s_acc > longitud:  # perfil triangular
        t_acc = math.sqrt(longitud / acel)
        v_pico = acel * t_acc
        s_acc = longitud / 2.0
    t_total = 2 * t_acc + (longitud - 2 * s_acc) / v_pico
    tiempos = []
    for i in range(n):
        s = longitud * i / (n - 1)
        if s <= s_acc:
            t = math.sqrt(2 * s / acel)
        elif s <= longitud - s_acc:
            t = t_acc + (s - s_acc) / v_pico
        else:
            t = t_total - math.sqrt(max(0.0, 2 * (longitud - s) / acel))
        tiempos.append(t)
    return np.array(tiempos)


def velocidades_por_diferencias(posiciones, tiempos):
    """Velocidades articulares por diferencias centradas; cero en los extremos
    para que el robot arranque y pare suave."""
    q = np.asarray(posiciones, dtype=float)
    t = np.asarray(tiempos, dtype=float)
    if len(t) < 3:
        return np.zeros_like(q)
    v = np.gradient(q, t, axis=0)
    v[0] = 0.0
    v[-1] = 0.0
    return v


def longitud_polilinea(puntos):
    p = np.asarray(puntos, dtype=float)
    if len(p) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def superficie_virtual(x, y, cx, cy, z_inicio, lado=0.10, alto_sobre=0.02,
                       alto_mesa=0.05):
    """Objeto ficticio para el modo simulación: un cubo de 'lado' centrado en
    (cx, cy) cuya cara superior está 'alto_sobre' por debajo de la posición
    inicial de la punta; fuera del cubo, la mesa está 'alto_mesa' por debajo."""
    if abs(x - cx) <= lado / 2 and abs(y - cy) <= lado / 2:
        return z_inicio - alto_sobre
    return z_inicio - alto_mesa


def guardar_ply(ruta, puntos):
    """Escribe una nube de puntos en formato PLY ASCII (lo abren Open3D,
    MeshLab, CloudCompare, Blender...)."""
    puntos = np.asarray(puntos, dtype=float).reshape(-1, 3)
    with open(ruta, 'w') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(puntos)}\n')
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('end_header\n')
        for x, y, z in puntos:
            f.write(f'{x:.6f} {y:.6f} {z:.6f}\n')


def leer_ply(ruta):
    with open(ruta) as f:
        lineas = f.read().splitlines()
    fin = lineas.index('end_header')
    datos = [list(map(float, l.split()[:3])) for l in lineas[fin + 1:] if l.strip()]
    return np.array(datos).reshape(-1, 3)


# --------------------------------------------------------------------------- seguimiento por fuerza
class FiltroPasaBajo:
    """Filtro exponencial de primer orden con frecuencia de corte fc (Hz)."""

    def __init__(self, fc):
        self.fc = fc
        self.valor = None

    def actualizar(self, x, dt):
        if self.valor is None or dt <= 0:
            self.valor = x
            return x
        a = 1.0 - math.exp(-2.0 * math.pi * self.fc * dt)
        self.valor += a * (x - self.valor)
        return self.valor


class EstimadorPendiente:
    """Pendiente dz/ds de la superficie a partir de los últimos puntos recorridos
    (s = avance a lo largo de la dirección de barrido)."""

    def __init__(self, ventana=0.0015, pendiente_max=1.0):
        self.ventana = ventana
        self.pmax = pendiente_max
        self.hist = []

    def agregar(self, s, z):
        self.hist.append((s, z))
        while len(self.hist) > 2 and self.hist[-1][0] - self.hist[1][0] > self.ventana:
            self.hist.pop(0)

    def pendiente(self):
        if len(self.hist) < 2:
            return 0.0
        (s0, z0), (s1, z1) = self.hist[0], self.hist[-1]
        if s1 - s0 < 0.5 * self.ventana:
            return 0.0
        return float(np.clip((z1 - z0) / (s1 - s0), -self.pmax, self.pmax))


def ley_seguimiento(f, f_ref, kp, banda_muerta, vel_avance, error_parada, pendiente,
                    vz_max):
    """Ley de control del seguimiento de superficie (todo en m, s, N).

    f > f_ref (aprieta demasiado)  -> sube; f < f_ref -> baja.
    El avance se frena cuanto mayor es el error de fuerza (se para si |error| >= error_parada)
    y se añade la pendiente estimada como feedforward en Z.
    Devuelve (velocidad de avance, velocidad vertical hacia arriba)."""
    e = f - f_ref
    e_bm = 0.0 if abs(e) < banda_muerta else e - math.copysign(banda_muerta, e)
    escala = min(1.0, max(0.0, 1.0 - abs(e) / error_parada))
    v_av = vel_avance * escala
    vz = kp * e_bm + pendiente * v_av
    vz = min(vz_max, max(-vz_max, vz))
    return v_av, vz
