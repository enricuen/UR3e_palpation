import math

import numpy as np

from palpado_ur import utilidades as ut


def test_rejilla():
    r = ut.rejilla_serpentina(0.3, 0.1, 0.14, 0.14, 0.02)
    assert len(r) == 64
    xs = sorted({round(x, 6) for x, _ in r})
    assert math.isclose(xs[0], 0.23) and math.isclose(xs[-1], 0.37)
    # zigzag: el último de la fila 0 y el primero de la fila 1 tienen la misma x
    assert math.isclose(r[7][0], r[8][0])


def test_trapecio_monotono_y_velocidad():
    t = ut.tiempos_trapecio(61, 0.06, 0.01, 0.1)
    assert t[0] == 0 and np.all(np.diff(t) > 0)
    # 6 cm a 1 cm/s con rampas de 0,1 s: 6,1 s
    assert math.isclose(t[-1], 6.1, rel_tol=1e-6)
    t2 = ut.tiempos_trapecio(11, 0.001, 0.05, 0.1)  # triangular
    assert np.all(np.diff(t2) > 0)
    assert math.isclose(t2[-1], 2 * math.sqrt(0.001 / 0.1), rel_tol=1e-6)


def test_quat_abajo():
    R = ut.quat_a_matriz(1, 0, 0, 0)  # giro de 180 grados en X: Z apunta hacia abajo
    assert np.allclose(R @ [0, 0, 1], [0, 0, -1])


def test_ply(tmp_path):
    p = np.random.rand(20, 3)
    f = tmp_path / 'a.ply'
    ut.guardar_ply(str(f), p)
    assert np.allclose(ut.leer_ply(str(f)), p, atol=1e-6)


def test_superficie_virtual():
    assert math.isclose(ut.superficie_virtual(0, 0, 0, 0, 0.2), 0.18)
    assert math.isclose(ut.superficie_virtual(0.06, 0, 0, 0, 0.2), 0.15)


def _simular(k, kp=0.0005, dt=0.01, retardo=3, f_ref=1.5, dist=0.02, semilla=0):
    """Superficie ondulada (±2 mm), rigidez k (N/m), ruido 0,15 N y 30 ms de retardo."""
    rng = np.random.default_rng(semilla)
    perfil = lambda x: 0.002 * np.sin(x / 0.004)  # noqa: E731
    z, s, t = perfil(0.0), 0.0, 0.0
    filtro = ut.FiltroPasaBajo(15.0)
    est = ut.EstimadorPendiente()
    cola = [(0.0, 0.0)] * retardo
    fuerzas = []
    while s < dist and t < 60:
        f = k * max(0.0, perfil(s) - z) + rng.normal() * 0.15
        ff = filtro.actualizar(f, dt)
        est.agregar(s, z)
        cola.append(ut.ley_seguimiento(ff, f_ref, kp, 0.1, 0.002, 1.0, est.pendiente(), 0.003))
        v_av, vz = cola.pop(0)
        z += vz * dt
        s += v_av * dt
        t += dt
        fuerzas.append(f)
    return np.array(fuerzas[50:]), t


def test_seguimiento_estable():
    for k in (1e3, 5e3, 2e4, 5e4):
        f, t = _simular(k)
        assert t < 30, f'no termina con k={k}'
        assert f.max() < 5.0, f'fuerza excesiva con k={k}: {f.max():.2f}'
        assert abs(f.mean() - 1.5) < 0.2


def test_ley_seguimiento_signos():
    v, vz = ut.ley_seguimiento(3.0, 1.5, 0.001, 0.1, 0.002, 1.0, 0.0, 0.003)
    assert v == 0.0 and vz > 0          # aprieta mucho: para y sube
    v, vz = ut.ley_seguimiento(0.0, 1.5, 0.001, 0.1, 0.002, 1.0, 0.0, 0.003)
    assert v == 0.0 and vz < 0          # sin contacto: para y baja
    v, vz = ut.ley_seguimiento(1.5, 1.5, 0.001, 0.1, 0.002, 1.0, 0.0, 0.003)
    assert v == 0.002 and vz == 0.0     # en consigna: avanza
