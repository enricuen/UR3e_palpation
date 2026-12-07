#!/usr/bin/env python3
"""
Seguimiento de superficie por fuerza (UR3e + ROS 2 Jazzy).

1. Pone a cero el sensor F/T con el robot quieto.
2. Baja en -Z (frame 'base' del robot) hasta sentir el contacto en
   /force_torque_sensor_broadcaster/wrench.
3. Se estabiliza en una fuerza de contacto muy suave (fuerza_objetivo).
4. Avanza 'distancia' en la dirección XY indicada regulando la altura con la
   fuerza medida: si aprieta de más sube, si pierde contacto baja. No supone
   que la superficie sea plana: estima la pendiente sobre la marcha y frena
   el avance cuando la fuerza se aleja de la consigna.
5. Sube 'subida' y devuelve el control al scaled_joint_trajectory_controller.

Mueve el robot con el twist_controller (velocidades cartesianas, speedl).
OJO: ese controlador no tiene timeout. Si este nodo muriese de golpe (kill -9),
el robot seguiría con la última velocidad: ten la mano en la parada del pendant.

Uso:
    ros2 run palpado_ur seguir_superficie
    ros2 run palpado_ur seguir_superficie --ros-args -p distancia:=0.02 -p fuerza_objetivo:=1.5
"""
#hdfkughdfg
#hdjuhdfw
#holaa
import csv
import os
import threading
import time
from datetime import datetime

import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time

import tf2_ros
from builtin_interfaces.msg import Duration as DurationMsg
from controller_manager_msgs.srv import ListControllers, SwitchController
from geometry_msgs.msg import TwistStamped, WrenchStamped
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from palpado_ur import utilidades as ut

# Estados
BAJANDO, ESTABILIZANDO, SIGUIENDO, SUBIENDO, ABORTANDO, FIN = (
    'BAJANDO', 'ESTABILIZANDO', 'SIGUIENDO', 'SUBIENDO', 'ABORTANDO', 'FIN')


class SeguidorSuperficie(Node):

    def __init__(self):
        super().__init__('seguir_superficie')
        p = self.declare_parameter
        # Trayectoria
        p('direccion', [1.0, 0.0])     # XY en el frame 'base' (el mismo que el pendant)
        p('distancia', 0.02)           # m a recorrer en contacto
        # Fuerzas (N)
        p('fuerza_objetivo', 1.5)      # contacto deseado, muy suave
        p('fuerza_contacto', 1.0)      # umbral para detectar el primer contacto
        p('fuerza_max', 5.0)           # por encima: parar y retirarse
        p('signo_fuerza', 0)           # 0 = automático; +1/-1 para fijarlo
        # Control
        p('kp', 0.0005)                # (m/s)/N
        p('banda_muerta', 0.1)         # N
        p('error_parada', 1.0)         # N: con este error el avance se detiene
        p('fc_filtro', 15.0)           # Hz
        p('frecuencia', 100.0)         # Hz del lazo
        # Velocidades (m/s)
        p('vel_bajada', 0.001)
        p('vel_avance', 0.002)
        p('vel_subida', 0.005)
        p('vz_max', 0.003)
        # Límites (m)
        p('bajada_max', 0.04)          # cuánto baja como máximo buscando contacto
        p('limite_z', 0.01)            # variación máxima de altura respecto al primer contacto
        p('subida', 0.01)              # cuánto sube al terminar
        # Varios
        p('longitud_palo', 0.15)
        p('frame_base', 'base')        # el twist_controller solo acepta 'base'
        p('frame_brida', 'tool0')
        p('topic_fuerza', '/force_torque_sensor_broadcaster/wrench')
        p('carpeta_salida', '~/palpado_datos')

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        d = np.array(g('direccion'), dtype=float)[:2]
        self.dir = d / np.linalg.norm(d)
        self.distancia = float(g('distancia'))
        self.f_ref, self.f_cont = float(g('fuerza_objetivo')), float(g('fuerza_contacto'))
        self.f_max = float(g('fuerza_max'))
        self.signo = int(g('signo_fuerza'))
        self.kp, self.bm = float(g('kp')), float(g('banda_muerta'))
        self.e_par = float(g('error_parada'))
        self.dt = 1.0 / float(g('frecuencia'))
        self.v_baj, self.v_av = float(g('vel_bajada')), float(g('vel_avance'))
        self.v_sub, self.vz_max = float(g('vel_subida')), float(g('vz_max'))
        self.baj_max, self.lim_z = float(g('bajada_max')), float(g('limite_z'))
        self.subida = float(g('subida'))
        self.L = float(g('longitud_palo'))
        self.frame_base, self.frame_brida = g('frame_base'), g('frame_brida')
        self.carpeta = os.path.expanduser(g('carpeta_salida'))

        for nombre, v in (('fuerza_objetivo', self.f_ref), ('fuerza_max', self.f_max)):
            if v <= 0:
                raise ValueError(f'{nombre} debe ser > 0')
        if not self.f_cont < self.f_max or not self.f_ref < self.f_max:
            raise ValueError('fuerza_contacto y fuerza_objetivo deben ser menores que fuerza_max')
        if max(self.v_baj, self.v_av, self.v_sub, self.vz_max) > 0.02:
            raise ValueError('Velocidades por encima de 20 mm/s: no permitidas en este nodo')

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        grupo_ctrl = MutuallyExclusiveCallbackGroup()
        grupo_srv = ReentrantCallbackGroup()
        self.pub_twist = self.create_publisher(TwistStamped, '/twist_controller/twist', 10)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_nube = self.create_publisher(PointCloud2, 'perfil_contacto', qos)
        self.create_subscription(WrenchStamped, g('topic_fuerza'), self.cb_fuerza, 10,
                                 callback_group=grupo_ctrl)
        self.cli_cero = self.create_client(Trigger, '/io_and_status_controller/zero_ftsensor',
                                           callback_group=grupo_srv)
        self.cli_lista = self.create_client(ListControllers,
                                            '/controller_manager/list_controllers',
                                            callback_group=grupo_srv)
        self.cli_switch = self.create_client(SwitchController,
                                             '/controller_manager/switch_controller',
                                             callback_group=grupo_srv)
        self.grupo_ctrl = grupo_ctrl

        # Estado compartido (todo se toca desde el mismo grupo de callbacks)
        self.filtro = ut.FiltroPasaBajo(float(g('fc_filtro')))
        self.pendiente = ut.EstimadorPendiente()
        self.R_fuerza = None          # rotación frame del sensor -> base
        self.fz = 0.0                 # fuerza Z filtrada en base (con signo del sensor)
        self.t_fuerza = None          # time.monotonic() del último mensaje
        self.t_msg_ant = None
        self.estado = None
        self.activo = False
        self.terminado = threading.Event()
        self.motivo = ''
        self.registro = []
        self.contador_contacto = 0
        self.t_estado = 0.0
        self.t_log = 0.0
        self.t_ok = 0.0
        self.frame_fuerza = 'tool0_controller'
        self.controladores_previos = []

    # ------------------------------------------------------------------ utilidades
    def esperar(self, fut, timeout, que):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f'Tiempo agotado esperando {que}')
            time.sleep(0.005)
        return fut.result()

    def punta(self):
        tf = self.tf_buffer.lookup_transform(self.frame_base, self.frame_brida, Time())
        t, q = tf.transform.translation, tf.transform.rotation
        R = ut.quat_a_matriz(q.x, q.y, q.z, q.w)
        return np.array([t.x, t.y, t.z]) + R @ np.array([0.0, 0.0, self.L]), R

    def enviar(self, v_xy=(0.0, 0.0), vz=0.0):
        m = TwistStamped()
        m.header.frame_id = self.frame_base
        m.header.stamp = self.get_clock().now().to_msg()
        m.twist.linear.x, m.twist.linear.y, m.twist.linear.z = float(v_xy[0]), float(v_xy[1]), float(vz)
        self.pub_twist.publish(m)

    def parar(self):
        for _ in range(5):
            self.enviar()
            time.sleep(0.005)

    def cambiar_estado(self, nuevo):
        self.get_logger().info(f'-> {nuevo}')
        self.estado = nuevo
        self.t_estado = time.monotonic()

    def abortar(self, motivo, retirar=True):
        if self.estado in (ABORTANDO, FIN):
            return
        self.enviar()
        self.motivo = motivo
        self.get_logger().error(f'ABORTO: {motivo}')
        if retirar:
            self.z_aborto = self.z_actual
            self.cambiar_estado(ABORTANDO)
        else:
            self.finalizar()

    def finalizar(self):
        self.enviar()
        self.activo = False
        self.estado = FIN
        self.terminado.set()

    # ------------------------------------------------------------------ callbacks
    def cb_fuerza(self, msg):
        ahora = time.monotonic()
        f = np.array([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z])
        if self.R_fuerza is None or not self.activo:
            try:
                tf = self.tf_buffer.lookup_transform(self.frame_base, msg.header.frame_id, Time())
                q = tf.transform.rotation
                self.R_fuerza = ut.quat_a_matriz(q.x, q.y, q.z, q.w)
            except tf2_ros.TransformException:
                return
        self.frame_fuerza = msg.header.frame_id
        dt = 0.002 if self.t_msg_ant is None else ahora - self.t_msg_ant
        self.t_msg_ant = ahora
        self.t_fuerza = ahora
        self.fz = self.filtro.actualizar(float((self.R_fuerza @ f)[2]), dt)
        # Detección del primer contacto a 500 Hz con la fuerza sin filtrar:
        # se para en el acto, sin esperar al lazo de 100 Hz.
        if self.activo and self.estado == BAJANDO:
            fz_bruta = float((self.R_fuerza @ f)[2])
            self.contador_contacto = (self.contador_contacto + 1
                                      if abs(fz_bruta) > self.f_cont else 0)
            if self.contador_contacto >= 3:
                self.enviar()
                self.contacto_detectado(fz_bruta)
        # Seguridad a la frecuencia del sensor (500 Hz), sin esperar al lazo
        if self.activo and np.linalg.norm(f) > self.f_max and self.estado not in (ABORTANDO, FIN):
            self.abortar(f'fuerza {np.linalg.norm(f):.2f} N > fuerza_max {self.f_max} N')

    def contacto_detectado(self, fz_bruta):
        if self.signo == 0:
            self.signo = 1 if fz_bruta > 0 else -1
            self.get_logger().info(f'Signo de la fuerza de contacto detectado: {self.signo:+d} '
                                   f'(puedes fijarlo con -p signo_fuerza:={self.signo})')
        elif self.signo * fz_bruta < 0:
            self.abortar('la fuerza de contacto tiene el signo contrario al esperado')
            return
        self.z_contacto = self.z_actual
        self.get_logger().info(f'CONTACTO a z = {self.z_contacto*1000:.2f} mm '
                               f'(F = {abs(fz_bruta):.2f} N)')
        self.cambiar_estado(ESTABILIZANDO)
        self.t_ok = time.monotonic()

    # Temporizador a 100 Hz. Mide retrasos y captura errores.
    def bucle(self):
        if not self.activo: # si lazo apagado no hace nada
            return
        try:
            self._bucle()
        except Exception as e:  # noqa: BLE001  cualquier fallo: parar el robot
            self.enviar()
            self.motivo = f'excepción en el lazo: {e}'
            self.get_logger().error(self.motivo)
            self.finalizar()
    # ciclo de control del lazo: VIGILA LLEGADA DATOS -> LEE POSICIÓN TCP -> CALCULA FUERZA CONTACTO -> EJECUTA MÁQUINA DE ESTADOS
    def _bucle(self):
        ahora = time.monotonic()
       # Vigilancia: si no llegan datos de fuerza en 0,1 s, abortar sin retirarse
        if self.t_fuerza is None or ahora - self.t_fuerza > 0.1:
            self.abortar('no llegan datos del sensor de fuerza', retirar=False)
            return
        # Posición actual de la punta (TF)
        try:
            p, R = self.punta()
        except tf2_ros.TransformException as e:
            self.abortar(f'TF no disponible: {e}', retirar=False)
            return
        self.z_actual = p[2]
        
        # Rotación sensor -> base
        try:
            tf = self.tf_buffer.lookup_transform(self.frame_base, self.frame_fuerza, Time())
            q = tf.transform.rotation
            self.R_fuerza = ut.quat_a_matriz(q.x, q.y, q.z, q.w)
        except tf2_ros.TransformException:
            pass
        # Fuerza de contacto con signo: positiva = apretando contra la superficie
        f = abs(self.fz) if self.signo == 0 else self.signo * self.fz
        e = self.estado

        # MÁQUINA DE ESTADOS
        if e == BAJANDO:
            # baja despacio; el contacto lo detecta cb_fuerza
            if self.z_inicio - p[2] > self.baj_max:
                self.abortar(f'sin contacto tras bajar {self.baj_max*1000:.0f} mm')
                return
            self.enviar(vz=-self.v_baj)

        elif e == ESTABILIZANDO:
            # regula la altura hasta llegar a fuerza_objetivo
            _, vz = ut.ley_seguimiento(f, self.f_ref, self.kp, self.bm, 0.0, self.e_par, 0.0,
                                       self.vz_max)
            self.enviar(vz=vz)
            if abs(f - self.f_ref) > 0.3:
                self.t_ok = ahora
            elif ahora - self.t_ok > 0.5:
                # 0,5 s seguidos dentro de ±0,3 N, empieza a avanzar desde aquí
                self.p_inicio = p.copy()
                self.cambiar_estado(SIGUIENDO)
            if ahora - self.t_estado > 5.0:
                self.abortar('no se estabiliza la fuerza en 5 s')
            if abs(p[2] - self.z_contacto) > self.lim_z:
                self.abortar('se salió de limite_z estabilizando')

        elif e == SIGUIENDO:
            # Se traza el recorrido en XY basado en la dirección pedida
            s = float(np.dot(p[:2] - self.p_inicio[:2], self.dir))
            if s >= self.distancia:
                # objetivo alcanzado: parar y subir
                self.enviar()
                self.z_fin = p[2]
                self.cambiar_estado(SUBIENDO)
                return
            if abs(p[2] - self.z_contacto) > self.lim_z:
                # se ha salido de los límites en z respecto al primer contacto
                self.abortar(f'altura fuera de ±{self.lim_z*1000:.0f} mm respecto al contacto')
                return
            # Ley de control: avance + corrección vertical
            self.pendiente.agregar(s, p[2])
            v, vz = ut.ley_seguimiento(f, self.f_ref, self.kp, self.bm, self.v_av, self.e_par,
                                       self.pendiente.pendiente(), self.vz_max)
            self.enviar(self.dir * v, vz) # se corrige la Z mandada
            self.registro.append([ahora - self.t0, s, p[0], p[1], p[2], f, v, vz])

           # Cada 0,5 s se escribe línea de estado en la terminal y se dibuja la nube en RViz
            if ahora - self.t_log > 0.5:
                self.t_log = ahora
                self.get_logger().info(f's = {s*1000:5.1f} mm | F = {f:4.2f} N | '
                                       f'dz = {(p[2]-self.z_contacto)*1000:+5.2f} mm | '
                                       f'pend = {self.pendiente.pendiente():+.2f}')
                self.publicar_nube()

        elif e == SUBIENDO:
            # sube 'subida' desde donde terminó y acaba
            if p[2] - self.z_fin >= self.subida:
                self.get_logger().info('Recorrido completado.')
                self.finalizar()
            else:
                self.enviar(vz=self.v_sub)

        elif e == ABORTANDO:
            # Se retira 5 mm hacia arriba como máximo 3 s y acaba
            if p[2] - self.z_aborto >= 0.005 or ahora - self.t_estado > 3.0:
                self.finalizar()
            else:
                self.enviar(vz=self.v_sub)

    # CONTROLADORES

    # Devuelve {nombre_controlador: estado} ('active' / 'inactive')
    def controladores(self):
        res = self.esperar(self.cli_lista.call_async(ListControllers.Request()), 5,
                           'list_controllers')
        return {c.name: c.state for c in res.controller}
    # Activa y desactiva controladores necesarios
    def switch(self, activar, desactivar):
        req = SwitchController.Request()
        req.activate_controllers = activar
        req.deactivate_controllers = desactivar
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = True
        req.timeout = DurationMsg(sec=3)
        res = self.esperar(self.cli_switch.call_async(req), 5, 'switch_controller')
        return res.ok
       
    # Comprobaciones previas, cero del sensor y cambio a twist_controller.
    def preparar(self):
        self.get_logger().info('Esperando TF, sensor y controller_manager...')
        for cli in (self.cli_lista, self.cli_switch, self.cli_cero):
            if not cli.wait_for_service(timeout_sec=10):
                raise RuntimeError(f'No responde {cli.srv_name}')
        t0 = time.monotonic()
        while True:
            try:
                p, R = self.punta() # Posición de la punta por TF
                break
            except tf2_ros.TransformException:
                if time.monotonic() - t0 > 10:
                    raise RuntimeError(f'No hay TF {self.frame_base} -> {self.frame_brida}')
                time.sleep(0.1)

        # Llegan mensajes del sensor de fuerza
        while self.t_fuerza is None:
            if time.monotonic() - t0 > 10:
                raise RuntimeError('No llegan mensajes de fuerza')
            time.sleep(0.05)
           
        # Aviso si el palo no apunta hacia abajo
        eje = R @ np.array([0, 0, 1.0])
        if eje[2] > -0.95:
            self.get_logger().warn(f'El palo no está vertical (eje Z herramienta = {eje.round(2)})')
        
        # Controladores: twist_controller existe y el robot está controlado (External Control)
        estados = self.controladores()
        if estados.get('twist_controller') is None:
            raise RuntimeError('No existe twist_controller en este driver')
        if estados.get('scaled_joint_trajectory_controller') != 'active' and \
                estados.get('twist_controller') != 'active':
            raise RuntimeError('scaled_joint_trajectory_controller no está activo: '
                               '¿está corriendo External Control?')

        # 1) cero del sensor con el robot quieto y sin contacto
        res = self.esperar(self.cli_cero.call_async(Trigger.Request()), 5, 'zero_ftsensor')
        if not res.success:
            raise RuntimeError(f'zero_ftsensor falló: {res.message}')
        time.sleep(0.6) # dejar que el filtro se asiente
        if abs(self.fz) > 0.5 * self.f_cont:
            raise RuntimeError(f'Tras poner a cero la fuerza Z sigue en {self.fz:.2f} N: '
                               '¿está tocando algo o vibrando?')

        # 2) cambiar a control por velocidad cartesiana
        # se guarda el controlador activo actual para devolverlo al final
        self.controladores_previos = [c for c in ('scaled_joint_trajectory_controller',
                                                  'joint_trajectory_controller')
                                      if estados.get(c) == 'active']
        self.enviar()  # el primer comando que vea el twist_controller será cero
        if estados.get('twist_controller') != 'active':
            if not self.switch(['twist_controller'], self.controladores_previos):
                raise RuntimeError('No se pudo activar twist_controller')
        time.sleep(0.2)
        self.get_logger().info('twist_controller activo.')
       
        # 3) arrancar: referencias iniciales, estado BAJANDO y temporizador del lazo
        self.z_inicio = p[2]
        self.z_actual = p[2]
        self.t0 = time.monotonic()
        self.cambiar_estado(BAJANDO)
        self.activo = True
        self.create_timer(self.dt, self.bucle, callback_group=self.grupo_ctrl)
       
    # Al salir, para el robot y devuelve el control al controlador de trayectorias.
    def restaurar(self):
        self.activo = False # apagar lazo
        self.parar() # velocidad a 0
        try:
            estados = self.controladores()
            if estados.get('twist_controller') == 'active':
                volver = self.controladores_previos or ['scaled_joint_trajectory_controller']
                if self.switch(volver, ['twist_controller']):
                    self.get_logger().info(f'Control devuelto a {volver}.')
                else:
                    raise RuntimeError('switch rechazado')
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(
                f'No se pudo restaurar los controladores ({e}). Hazlo a mano:\n'
                '  ros2 control switch_controllers --deactivate twist_controller '
                '--activate scaled_joint_trajectory_controller')

    # SALIDA
   
    # Publica en /perfil_contacto los puntos recorridos (1 de cada 5) para verlos en RViz.   
    def publicar_nube(self):
        if not self.registro:
            return
        h = Header()
        h.frame_id = self.frame_base
        h.stamp = self.get_clock().now().to_msg()
        pts = [r[2:5] for r in self.registro[::5]]
        self.pub_nube.publish(point_cloud2.create_cloud_xyz32(h, pts)) # x, y, z

    # Guarda CSV (todas las columnas) y PLY (x, y, z), y escribe un resumen.
    def guardar(self):
        if not self.registro:
            return
        os.makedirs(self.carpeta, exist_ok=True)
        base = os.path.join(self.carpeta, datetime.now().strftime('seguimiento_%Y%m%d_%H%M%S'))
        with open(base + '.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 's', 'x', 'y', 'z', 'fuerza', 'v_avance', 'vz'])
            w.writerows(self.registro)
        ut.guardar_ply(base + '.ply', [r[2:5] for r in self.registro])
       
        # estadísticas de fuerza y variación de altura
        fuerzas = np.array([r[5] for r in self.registro])
        z = np.array([r[4] for r in self.registro])
        self.get_logger().info(
            f'Guardado {base}.csv/.ply ({len(self.registro)} muestras, frame {self.frame_base}). '
            f'Fuerza: media {fuerzas.mean():.2f} N, máx {fuerzas.max():.2f} N, '
            f'mín {fuerzas.min():.2f} N. Variación de altura: {np.ptp(z)*1000:.2f} mm')


def main():
   # Inicializa ROS sin su gestor de Ctrl+C para que sea una excepción normal y dé tiempo a parar el robot antes de cerrar.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    # Crea el nodo y pone el ejecutor de ROS en un hilo aparte
    nodo = SeguidorSuperficie()
    ejecutor = MultiThreadedExecutor()
    ejecutor.add_node(nodo)
    threading.Thread(target=ejecutor.spin, daemon=True).start()
    try:
        nodo.preparar()
        while not nodo.terminado.wait(0.1):
            # esperar a que la máquina llegue a FIN
            pass
        if nodo.motivo:
            nodo.get_logger().warn(f'Terminado con aborto: {nodo.motivo}')
    except KeyboardInterrupt:
        nodo.get_logger().warn('Interrumpido por el usuario: parando.')
    except Exception as e:  # noqa: BLE001
        nodo.get_logger().error(str(e))
    finally:
        # parar, restaurar controladores, guardar datos y cerrar ROS
        nodo.restaurar()
        nodo.guardar()
        nodo.publicar_nube()
        time.sleep(0.3)
        ejecutor.shutdown()
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
