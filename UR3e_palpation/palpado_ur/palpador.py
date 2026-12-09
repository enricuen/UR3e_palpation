#!/usr/bin/env python3
"""
Palpado táctil con UR3e + ROS 2 Jazzy.

Recorre una rejilla sobre el objeto. En cada punto baja en vertical despacio
con la detección de contacto del robot activada (tool contact). Cuando el palo
toca algo, el robot se para, retrocede al primer punto de contacto y el nodo
guarda la posición de la punta. Con todos los toques forma una nube de puntos
que publica en /nube_palpado (RViz) y guarda en .ply y .csv.

Requisitos en marcha:
  - ur_robot_driver (ur_control.launch.py) con el programa External Control
    ejecutándose en el pendant.
  - ur_moveit_config (ur_moveit.launch.py): se usa su servicio
    /compute_cartesian_path para obtener trayectorias rectas.

Antes de lanzar: coloca el palo vertical apuntando hacia abajo, con la punta
unos 2 cm por encima del centro del objeto. Esa posición es el origen del
barrido y la altura de traslado.
"""

import csv
import math
import os
import threading
import time
from datetime import datetime

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time

import tf2_ros
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers, SwitchController
from geometry_msgs.msg import Pose
from moveit_msgs.srv import GetCartesianPath
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from ur_msgs.action import FollowJointTrajectoryUntil

from palpado_ur import utilidades as ut


class Interrumpido(Exception):
    pass


class Palpador(Node):

    def __init__(self):
        super().__init__('palpador')
        p = self.declare_parameter
        # Robot / MoveIt
        p('grupo_moveit', 'ur_manipulator')
        p('frame_base', 'base_link')
        p('frame_brida', 'tool0')
        p('controlador', 'scaled_joint_trajectory_controller')
        # Herramienta
        p('longitud_palo', 0.15)      # m, de la brida (tool0) a la punta, eje Z de tool0
        p('radio_punta', 0.0)         # m, radio de la punta si es una bola
        # Barrido
        p('lado_x', 0.14)             # m, ancho de la rejilla (objeto 10 cm + márgenes)
        p('lado_y', 0.14)
        p('paso', 0.02)               # m, separación entre toques
        p('profundidad_max', 0.06)    # m, cuánto baja como máximo desde la altura de traslado
        p('z_minimo', 0.002)          # m en frame_base: la punta nunca baja de aquí
        # Velocidades
        p('vel_palpado', 0.01)        # m/s al bajar buscando contacto
        p('vel_traslado', 0.05)       # m/s entre puntos
        p('acel', 0.1)                # m/s^2
        # Varios
        p('poner_a_cero_ft', True)
        p('simular_contacto', False)  # SOLO con use_mock_hardware: objeto ficticio
        p('carpeta_salida', '~/palpado_datos')

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.grupo = g('grupo_moveit')
        self.frame_base = g('frame_base')
        self.frame_brida = g('frame_brida')
        self.controlador = g('controlador')
        self.L = float(g('longitud_palo'))
        self.radio = float(g('radio_punta'))
        self.lado_x, self.lado_y = float(g('lado_x')), float(g('lado_y'))
        self.paso = float(g('paso'))
        self.prof = float(g('profundidad_max'))
        self.z_min = float(g('z_minimo'))
        self.v_palp, self.v_tras = float(g('vel_palpado')), float(g('vel_traslado'))
        self.acel = float(g('acel'))
        self.cero_ft = bool(g('poner_a_cero_ft'))
        self.simular = bool(g('simular_contacto'))
        self.carpeta = os.path.expanduser(g('carpeta_salida'))

        cb = ReentrantCallbackGroup()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.cli_cart = self.create_client(GetCartesianPath, '/compute_cartesian_path',
                                           callback_group=cb)
        self.cli_cero = self.create_client(Trigger, '/io_and_status_controller/zero_ftsensor',
                                           callback_group=cb)
        self.cli_lista = self.create_client(ListControllers, '/controller_manager/list_controllers',
                                            callback_group=cb)
        self.cli_switch = self.create_client(SwitchController,
                                             '/controller_manager/switch_controller',
                                             callback_group=cb)
        self.act_tray = ActionClient(self, FollowJointTrajectory,
                                     f'/{self.controlador}/follow_joint_trajectory',
                                     callback_group=cb)
        self.act_until = ActionClient(self, FollowJointTrajectoryUntil,
                                      '/trajectory_until_node/execute', callback_group=cb)

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_nube = self.create_publisher(PointCloud2, 'nube_palpado', qos)

        self.puntos = []        # [x, y, z] en frame_base
        self.registro = []      # filas para el CSV
        self.goal_activo = None
        self.lock = threading.Lock()
        self.create_timer(1.0, self.publicar_nube)

    # ------------------------------------------------------------------ utilidades ROS
    def esperar(self, futuro, timeout=None, que='operación'):
        t0 = time.monotonic()
        while not futuro.done():
            if not rclpy.ok():
                raise Interrumpido()
            if timeout is not None and time.monotonic() - t0 > timeout:
                raise RuntimeError(f'Tiempo agotado esperando {que}')
            time.sleep(0.005)
        return futuro.result()

    def pose_brida(self):
        """Posición (3,) y rotación (3x3) de tool0 en frame_base, más el cuaternión."""
        tf = self.tf_buffer.lookup_transform(self.frame_base, self.frame_brida, Time())
        t, q = tf.transform.translation, tf.transform.rotation
        return np.array([t.x, t.y, t.z]), ut.quat_a_matriz(q.x, q.y, q.z, q.w), q

    def punta_desde_brida(self, p, R):
        return p + R @ np.array([0.0, 0.0, self.L])

    def esperar_todo(self):
        self.get_logger().info('Esperando TF, MoveIt y el driver...')
        t0 = time.monotonic()
        while rclpy.ok():
            try:
                self.pose_brida()
                break
            except tf2_ros.TransformException:
                if time.monotonic() - t0 > 15:
                    raise RuntimeError(f'No hay TF {self.frame_base} -> {self.frame_brida}')
                time.sleep(0.2)
        if not self.cli_cart.wait_for_service(timeout_sec=15):
            raise RuntimeError('No está /compute_cartesian_path: ¿has lanzado ur_moveit.launch.py?')
        if not self.act_tray.wait_for_server(timeout_sec=10):
            raise RuntimeError(f'No responde /{self.controlador}/follow_joint_trajectory')
        if not self.simular:
            self.activar_tool_contact()
            if not self.act_until.wait_for_server(timeout_sec=10):
                raise RuntimeError('No responde /trajectory_until_node/execute')

    def activar_tool_contact(self):
        if not self.cli_lista.wait_for_service(timeout_sec=10):
            raise RuntimeError('No responde el controller_manager')
        lista = self.esperar(self.cli_lista.call_async(ListControllers.Request()), 10,
                             'lista de controladores')
        estados = {c.name: c.state for c in lista.controller}
        activar = [c for c in (self.controlador, 'tool_contact_controller')
                   if estados.get(c) != 'active']
        if not activar:
            return
        self.get_logger().info(f'Activando controladores: {activar}')
        req = SwitchController.Request()
        req.activate_controllers = activar
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = True
        req.timeout = DurationMsg(sec=5)
        res = self.esperar(self.cli_switch.call_async(req), 10, 'switch_controller')
        if not res.ok:
            raise RuntimeError(f'No se pudieron activar {activar}. Comprueba que el '
                               'programa External Control está en marcha.')

    def poner_a_cero(self):
        if not self.cero_ft or self.simular:
            return
        time.sleep(0.3)  # dejar que se amortigüen vibraciones
        if self.cli_cero.wait_for_service(timeout_sec=2):
            res = self.esperar(self.cli_cero.call_async(Trigger.Request()), 5, 'zero_ftsensor')
            if not res.success:
                self.get_logger().warn(f'zero_ftsensor falló: {res.message}')
            time.sleep(0.2)
        else:
            self.get_logger().warn('Servicio zero_ftsensor no disponible')

    # ------------------------------------------------------------------ movimiento
    def planificar(self, puntas, vel, q_orient):
        """Trayectoria articular que lleva la PUNTA en línea recta por 'puntas'
        (lista de xyz en frame_base) manteniendo la orientación actual."""
        p_act, R, _ = self.pose_brida()
        offset = R @ np.array([0.0, 0.0, self.L])
        poses = []
        for xyz in puntas:
            if xyz[2] < self.z_min:
                raise RuntimeError(f'Punto por debajo de z_minimo: {xyz}')
            pose = Pose()
            b = np.asarray(xyz) - offset
            pose.position.x, pose.position.y, pose.position.z = map(float, b)
            pose.orientation = q_orient
            poses.append(pose)

        req = GetCartesianPath.Request()
        req.header.frame_id = self.frame_base
        req.header.stamp = self.get_clock().now().to_msg()
        req.start_state.is_diff = True
        req.group_name = self.grupo
        req.link_name = self.frame_brida
        req.waypoints = poses
        req.max_step = 0.001
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        res = self.esperar(self.cli_cart.call_async(req), 10, 'compute_cartesian_path')
        if res.fraction < 0.999:
            raise RuntimeError(f'MoveIt solo pudo planificar el {res.fraction*100:.1f}% '
                               'del camino recto (¿singularidad o fuera de alcance?)')

        tray = res.solution.joint_trajectory
        n = len(tray.points)
        longitud = ut.longitud_polilinea([self.punta_desde_brida(p_act, R)] + list(puntas))
        tiempos = ut.tiempos_trapecio(n, longitud, vel, self.acel)
        q = np.array([pt.positions for pt in tray.points])
        v = ut.velocidades_por_diferencias(q, tiempos)
        # El primer punto es el estado actual: se quita para no mandar t=0.
        nuevos = []
        for i in range(1, n):
            pt = tray.points[i]
            pt.velocities = v[i].tolist()
            pt.accelerations = []
            pt.effort = []
            t = float(tiempos[i])
            pt.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
            nuevos.append(pt)
        tray.points = nuevos
        tray.header.stamp.sec, tray.header.stamp.nanosec = 0, 0
        return tray

    def _enviar(self, cliente, goal, que):
        gh = self.esperar(cliente.send_goal_async(goal), 10, f'aceptación de {que}')
        if not gh.accepted:
            raise RuntimeError(f'{que}: objetivo rechazado')
        with self.lock:
            self.goal_activo = gh
        try:
            dur = goal.trajectory.points[-1].time_from_start
            limite = dur.sec + dur.nanosec * 1e-9 + 30
            return self.esperar(gh.get_result_async(), limite, f'resultado de {que}').result
        finally:
            with self.lock:
                self.goal_activo = None

    def mover(self, tray):
        if not tray.points:
            return
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = tray
        res = self._enviar(self.act_tray, goal, 'traslado')
        if res.error_code != 0:
            raise RuntimeError(f'Traslado fallido ({res.error_code}): {res.error_string}')

    def bajar_hasta_contacto(self, tray):
        goal = FollowJointTrajectoryUntil.Goal()
        goal.trajectory = tray
        goal.until_type = FollowJointTrajectoryUntil.Goal.TOOL_CONTACT
        res = self._enviar(self.act_until, goal, 'palpado')
        if res.error_code != 0:
            raise RuntimeError(f'Palpado fallido ({res.error_code}): {res.error_string}')
        return res.until_condition_result == FollowJointTrajectoryUntil.Result.TRIGGERED

    def cancelar(self):
        with self.lock:
            gh = self.goal_activo
        if gh is not None:
            self.get_logger().warn('Cancelando el movimiento en curso...')
            fut = gh.cancel_goal_async()
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 3:
                time.sleep(0.01)

    # ------------------------------------------------------------------ barrido
    def barrido(self):
        self.esperar_todo()
        p0, R0, q0 = self.pose_brida()
        punta0 = self.punta_desde_brida(p0, R0)
        eje = R0 @ np.array([0, 0, 1.0])
        if eje[2] > -0.95:
            self.get_logger().warn(
                f'El palo no está vertical hacia abajo (eje Z de tool0 = {eje.round(2)}). '
                'La compensación del radio y el palpado asumen que baja en -Z.')
        cx, cy, z_tras = punta0
        if z_tras - self.prof < self.z_min:
            if z_tras - self.z_min < 0.001:
                raise RuntimeError(f'Punta en z = {z_tras*1000:.1f} mm, por debajo de z_minimo. '
                                   f'Usa -p z_minimo:={z_tras - 0.1:.3f}')
            self.prof = z_tras - self.z_min
            self.get_logger().warn(f'profundidad_max recortada a {self.prof:.3f} m por z_minimo')

        rejilla = ut.rejilla_serpentina(cx, cy, self.lado_x, self.lado_y, self.paso)
        self.get_logger().info(
            f'Origen punta: ({cx:.3f}, {cy:.3f}, {z_tras:.3f}) m en {self.frame_base}. '
            f'{len(rejilla)} toques, paso {self.paso*1000:.0f} mm, '
            f'modo {"SIMULADO" if self.simular else "REAL (tool contact)"}.')

        for i, (x, y) in enumerate(rejilla, 1):
            # 1) subir a la altura de traslado y desplazarse sobre el punto
            p, R, _ = self.pose_brida()
            pa = self.punta_desde_brida(p, R)
            ruta = []
            if pa[2] < z_tras - 0.0005:
                ruta.append([pa[0], pa[1], z_tras])
            if math.hypot(x - pa[0], y - pa[1]) > 0.0005:
                ruta.append([x, y, z_tras])
            if ruta:
                self.mover(self.planificar(ruta, self.v_tras, q0))

            # 2) sensor a cero con el robot quieto y sin tocar nada
            self.poner_a_cero()

            # 3) bajar buscando contacto
            if self.simular:
                z_obj = ut.superficie_virtual(x, y, cx, cy, z_tras) + self.radio
                self.mover(self.planificar([[x, y, z_obj]], self.v_palp, q0))
                contacto = True
            else:
                tray = self.planificar([[x, y, z_tras - self.prof]], self.v_palp, q0)
                contacto = self.bajar_hasta_contacto(tray)

            # 4) registrar
            if contacto:
                time.sleep(0.3)  # tras el contacto el robot retrocede: esperar a que pare
                p, R, _ = self.pose_brida()
                c = self.punta_desde_brida(p, R)
                punto = [c[0], c[1], c[2] - self.radio]  # superficie bajo el centro de la bola
                self.puntos.append(punto)
                self.get_logger().info(f'[{i}/{len(rejilla)}] contacto en '
                                       f'({punto[0]:.4f}, {punto[1]:.4f}, {punto[2]:.4f})')
            else:
                self.get_logger().warn(f'[{i}/{len(rejilla)}] sin contacto en '
                                       f'({x:.3f}, {y:.3f}) tras bajar {self.prof*1000:.0f} mm')
            self.registro.append([i, x, y, int(contacto)] + (punto if contacto else ['', '', '']))
            self.publicar_nube()

        # volver arriba al terminar
        p, R, _ = self.pose_brida()
        pa = self.punta_desde_brida(p, R)
        self.mover(self.planificar([[pa[0], pa[1], z_tras]], self.v_tras, q0))
        self.get_logger().info('Barrido terminado.')

    # ------------------------------------------------------------------ salida
    def publicar_nube(self):
        if not self.puntos:
            return
        h = Header()
        h.frame_id = self.frame_base
        h.stamp = self.get_clock().now().to_msg()
        self.pub_nube.publish(point_cloud2.create_cloud_xyz32(h, self.puntos))

    def guardar(self):
        if not self.puntos:
            self.get_logger().warn('No hay puntos que guardar.')
            return
        os.makedirs(self.carpeta, exist_ok=True)
        base = os.path.join(self.carpeta, datetime.now().strftime('palpado_%Y%m%d_%H%M%S'))
        ut.guardar_ply(base + '.ply', self.puntos)
        with open(base + '.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['n', 'x_objetivo', 'y_objetivo', 'contacto', 'x', 'y', 'z'])
            w.writerows(self.registro)
        self.get_logger().info(f'{len(self.puntos)} puntos guardados en {base}.ply y .csv '
                               f'(frame {self.frame_base}, metros)')


def main():
    # Gestionamos Ctrl+C nosotros para poder cancelar el movimiento antes de salir.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    nodo = Palpador()
    ejecutor = MultiThreadedExecutor()
    ejecutor.add_node(nodo)
    hilo = threading.Thread(target=ejecutor.spin, daemon=True)
    hilo.start()
    try:
        nodo.barrido()
    except KeyboardInterrupt:
        nodo.get_logger().warn('Interrumpido por el usuario.')
        nodo.cancelar()
    except Exception as e:  # noqa: BLE001
        nodo.get_logger().error(str(e))
        nodo.cancelar()
    finally:
        nodo.guardar()
        nodo.publicar_nube()
        time.sleep(0.5)
        ejecutor.shutdown()
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
