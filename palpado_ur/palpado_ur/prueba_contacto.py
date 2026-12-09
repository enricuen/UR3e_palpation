#!/usr/bin/env python3
"""
Prueba mínima de contacto: desde la posición actual, baja en -Z (frame base_link)
hasta que el robot detecta contacto y después sube 'subida' metros.

Uso (con el driver y MoveIt ya lanzados, palo vertical sobre el objeto):
    ros2 run palpado_ur prueba_contacto --ros-args -p longitud_palo:=0.15
    ros2 run palpado_ur prueba_contacto --ros-args -p repeticiones:=5   # repetibilidad

Parámetros propios: subida (m, defecto 0.02), repeticiones (defecto 1).
Usa además los de palpador: profundidad_max, vel_palpado, vel_traslado, z_minimo,
longitud_palo, simular_contacto...
"""

import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions

from palpado_ur.palpador import Palpador


class PruebaContacto(Palpador):

    def __init__(self):
        super().__init__()
        self.subida = float(self.declare_parameter('subida', 0.02).value)
        self.repeticiones = int(self.declare_parameter('repeticiones', 1).value)
        self.get_logger().info(
            f'Prueba de contacto: baja hasta {self.prof*1000:.0f} mm a '
            f'{self.v_palp*1000:.0f} mm/s, sube {self.subida*1000:.0f} mm, '
            f'{self.repeticiones} vez/veces.')

    def un_toque(self, q0):
        p, R, _ = self.pose_brida()
        inicio = self.punta_desde_brida(p, R)
        x, y, z = inicio
        self.poner_a_cero()

        if self.simular:
            z_obj = z - 0.02  # superficie ficticia 2 cm por debajo
            self.mover(self.planificar([[x, y, z_obj]], self.v_palp, q0))
            contacto = True
        else:
            destino = z - self.prof
            if destino < self.z_min:
                if z - self.z_min < 0.001:
                    raise RuntimeError(
                        f'La punta está en z = {z*1000:.1f} mm (base_link), por debajo de '
                        f'z_minimo = {self.z_min*1000:.1f} mm. Baja z_minimo por debajo de la '
                        f'mesa, p. ej. -p z_minimo:={z - 0.1:.3f}')
                self.get_logger().warn(f'Bajada recortada a {(z - self.z_min)*1000:.1f} mm '
                                       'por z_minimo')
                destino = self.z_min
            assert destino < z, 'el destino de la bajada debe estar por debajo de la punta'
            self.get_logger().info(f'Punta en z = {z*1000:.1f} mm; baja hasta como mucho '
                                   f'{destino*1000:.1f} mm (base_link)')
            contacto = self.bajar_hasta_contacto(
                self.planificar([[x, y, destino]], self.v_palp, q0))

        time.sleep(0.3)
        p, R, _ = self.pose_brida()
        punta = self.punta_desde_brida(p, R)
        bajado = (z - punta[2]) * 1000
        if contacto:
            self.get_logger().info(
                f'CONTACTO a z = {punta[2]*1000:.2f} mm (base_link), '
                f'tras bajar {bajado:.1f} mm')
        else:
            self.get_logger().warn(f'Sin contacto: bajó {bajado:.1f} mm completos')

        # subir
        self.mover(self.planificar([[punta[0], punta[1], punta[2] + self.subida]],
                                   self.v_tras, q0))
        return punta[2] if contacto else None

    def ejecutar(self):
        self.esperar_todo()
        _, _, q0 = self.pose_brida()
        alturas = []
        for i in range(self.repeticiones):
            if self.repeticiones > 1:
                self.get_logger().info(f'--- Toque {i + 1}/{self.repeticiones} ---')
            z = self.un_toque(q0)
            if z is not None:
                alturas.append(z)
        if len(alturas) > 1:
            a = np.array(alturas) * 1000
            self.get_logger().info(
                f'Repetibilidad: {len(a)} contactos, media {a.mean():.2f} mm, '
                f'desv. típica {a.std(ddof=1):.3f} mm, rango {np.ptp(a):.3f} mm')


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    nodo = PruebaContacto()
    ejecutor = MultiThreadedExecutor()
    ejecutor.add_node(nodo)
    threading.Thread(target=ejecutor.spin, daemon=True).start()
    try:
        nodo.ejecutar()
    except KeyboardInterrupt:
        nodo.get_logger().warn('Interrumpido por el usuario.')
        nodo.cancelar()
    except Exception as e:  # noqa: BLE001
        nodo.get_logger().error(str(e))
        nodo.cancelar()
    finally:
        ejecutor.shutdown()
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()