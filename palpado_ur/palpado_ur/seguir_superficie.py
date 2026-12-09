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
    chrt -f 45 taskset -c 7 ros2 run palpado_ur seguir_superficie --ros-args \
  -p longitud_palo:=0.67 -p signo_fuerza:=1 \
  -p puntos:="[-0.027, 0.031, 0.002, 0.056, 0.027, 0.029, 0.0, 0.0]"
"""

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
        p('distancia', 0.02)           # Distancia a recorrer en linea recta (solo si no se pasan puntos)
        p('puntos', [0.0])             # ruta XY relativa al contacto: [x1, y1, x2, y2, ...] (m)
        p('tolerancia_punto', 0.0005)  # m: distancia para dar un punto por alcanzado
        p('desplazamiento_max', 0.1)   # m: ningún punto puede estar más lejos que esto del contacto
        # Fuerzas (N)
        p('fuerza_objetivo', 1.5)      # contacto deseado, muy suave. Fuerza que el controlador intenta mantener
        p('fuerza_contacto', 1.0)      # umbral para detectar el primer contacto
        p('fuerza_max', 10.0)          # Fuerza máxima registrada antes de abortar
        p('signo_fuerza', 0)           # 0 = automático; +1/-1 para fijarlo
        # Control
        p('kp', 0.0005)                # (m/s)/N 
        p('banda_muerta', 0.1)         # N Fuerza que marca la fuerza mínima del error para que actúe el control proporcional
        p('error_parada', 1.0)         # N: error máximo de fuerza que puede haber, si se supera se frena el avance
        p('fc_filtro', 15.0)           # Hz Frecuencia de corte del filtro paso bajo que se aplica a la fuerza medida. 
        p('frecuencia', 100.0)         # Hz del lazo
        # Velocidades (m/s)
        p('vel_bajada', 0.001)
        p('vel_avance', 0.002)
        p('vel_subida', 0.005)
        p('vz_max', 0.003)
        # Límites (m)
        p('bajada_max', 0.04)          # cuánto baja como máximo buscando contacto
        p('limite_z', 0.05)          # variación máxima de altura respecto al primer contacto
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
        lista = [float(v) for v in g('puntos')]
        if len(lista) >= 2:
            if len(lista) % 2:
                raise ValueError('puntos debe tener un número par de valores: x1, y1, x2, y2, ...')
            self.puntos_rel = np.array(lista).reshape(-1, 2)   # cada fila = (x, y) relativo
            # Seguridad: un error al teclear (0.56 en vez de 0.056) no debe mandar el robot lejos
            d_max = float(g('desplazamiento_max'))
            lejos = float(np.linalg.norm(self.puntos_rel, axis=1).max())
            if lejos > d_max:
                raise ValueError(f'Hay un punto a {lejos*1000:.0f} mm del contacto: '
                                 f'más que desplazamiento_max ({d_max*1000:.0f} mm)')
        else:
            self.puntos_rel = None                              # sin ruta: modo direccion/distancia
        self.tol_punto = float(g('tolerancia_punto'))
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
                raise ValueError(f'{nombre} debe ser > 0') #Comprobación de que las fuerzas de referencia y máxima introducidas sean mayores a 0
        if not self.f_cont < self.f_max or not self.f_ref < self.f_max: #   Comprobación de que la fuerza de referencia y de contacto sean menores a la máxima
            raise ValueError('fuerza_contacto y fuerza_objetivo deben ser menores que fuerza_max')
        if max(self.v_baj, self.v_av, self.v_sub, self.vz_max) > 0.02:  #Comprobación de que todas las velocidades deben estar por debajo de 0.02
            raise ValueError('Velocidades por encima de 20 mm/s: no permitidas en este nodo')

        #Subscripciones a los topic tf del driver para obtener transformadas
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        grupo_ctrl = MutuallyExclusiveCallbackGroup() #Grupo de callbacks que NO se ejecutan a la vez (se turnan)
        grupo_srv = ReentrantCallbackGroup()
        self.pub_twist = self.create_publisher(TwistStamped, '/twist_controller/twist', 10) #Publicador para enviar velocidades lineales y angulares al robot
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_nube = self.create_publisher(PointCloud2, 'perfil_contacto', qos) #Publica los puntos con los que la punta toca la superficie
        self.create_subscription(WrenchStamped, g('topic_fuerza'), self.cb_fuerza, 10,
                                 callback_group=grupo_ctrl) #Subscripción al sensor de fuerza del robot
        
        #Creación de clientes que solicitan un servicio
        self.cli_cero = self.create_client(Trigger, '/io_and_status_controller/zero_ftsensor',
                                           callback_group=grupo_srv) #Pone a 0 el sensor de fuerza
        self.cli_lista = self.create_client(ListControllers,
                                            '/controller_manager/list_controllers',
                                            callback_group=grupo_srv) #Pregunta por los controladores disponibles
        self.cli_switch = self.create_client(SwitchController,
                                             '/controller_manager/switch_controller',
                                             callback_group=grupo_srv) #Cambia de controlador, activa twist_controllery desactiva otros, luego hace el proceso inverso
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
    #Se utiliza al lanzar algunos clientes para controlar que la respuesta llegue en un tiempo máximo permitido
    def esperar(self, fut, timeout, que):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f'Tiempo agotado esperando {que}')
            time.sleep(0.005)
        return fut.result()

    #Calcula la posición de la punta en base a las transforadas    
    def punta(self):
        tf = self.tf_buffer.lookup_transform(self.frame_base, self.frame_brida, Time())
        t, q = tf.transform.translation, tf.transform.rotation
        R = ut.quat_a_matriz(q.x, q.y, q.z, q.w)
        return np.array([t.x, t.y, t.z]) + R @ np.array([0.0, 0.0, self.L]), R

    #Construye y publica un mensaje con las velocidades para el robot
    def enviar(self, v_xy=(0.0, 0.0), vz=0.0):
        m = TwistStamped()
        m.header.frame_id = self.frame_base
        m.header.stamp = self.get_clock().now().to_msg()
        m.twist.linear.x, m.twist.linear.y, m.twist.linear.z = float(v_xy[0]), float(v_xy[1]), float(vz)
        self.pub_twist.publish(m)

    #Envia un mensaje con velocidad 0 para parar el robot
    def parar(self):
        for _ in range(5):
            self.enviar()
            time.sleep(0.005)

    #Cambia el estado de la máquina de estados a uno nuevo que se pasa como argumento
    def cambiar_estado(self, nuevo):
        self.get_logger().info(f'-> {nuevo}')
        self.estado = nuevo
        self.t_estado = time.monotonic()

    #Función de emergencia que se llama cuando ocurre un error, se guarda el motivo y se cambia el estado a ABORTANDO o FIN según corresponda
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

    #Función que se llama al finalizar el proceso, envía un mensaje de parada, cambia el estado a FIN y activa el evento terminado
    def finalizar(self):
        self.enviar()
        self.activo = False
        self.estado = FIN
        self.terminado.set()

    
    # ------------------------------------------------------------------ callbacks
    #Función que se ejecuta cada vez que llega un mensaje del sensor de fuerza, calcula la fuerza en el sistema de referencia de la base y filtra la componente Z. También detecta el primer contacto y aborta si la fuerza supera el máximo permitido.
    def cb_fuerza(self, msg):
        ahora = time.monotonic()
        f = np.array([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z])
        #Obtiene la matriz de rotación del extremo respecto a la base del robot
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
        self.fz = self.filtro.actualizar(float((self.R_fuerza @ f)[2]), dt)#Transforma las fuerzas del sensor al sistema de referencia de la base y se queda con la componente z para filtrar la fuerza en esa dirección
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
        self.cambiar_estado(ESTABILIZANDO)#Deja de bajar y pasa a estabilizar la fuerza de contacto para mantenerla en el valor deseado. Se pasa a este estado cuando se detecta el primer contacto con la superficie.
        self.t_ok = time.monotonic()

    def bucle(self):
        if not self.activo:
            return
        try:
            self._bucle()
        except Exception as e:  # noqa: BLE001  cualquier fallo: parar el robot
            self.enviar()
            self.motivo = f'excepción en el lazo: {e}'
            self.get_logger().error(self.motivo)
            self.finalizar()

    def _bucle(self):
        ahora = time.monotonic()
        if self.t_fuerza is None or ahora - self.t_fuerza > 0.1:
            self.abortar('no llegan datos del sensor de fuerza', retirar=False)
            return
        try:
            p, R = self.punta()
        except tf2_ros.TransformException as e:
            self.abortar(f'TF no disponible: {e}', retirar=False)
            return
        self.z_actual = p[2]
        # Rotación del sensor actualizada a ritmo del lazo (la orientación no cambia)
        try:
            tf = self.tf_buffer.lookup_transform(self.frame_base, self.frame_fuerza, Time())
            q = tf.transform.rotation
            self.R_fuerza = ut.quat_a_matriz(q.x, q.y, q.z, q.w)
        except tf2_ros.TransformException:
            pass

        f = abs(self.fz) if self.signo == 0 else self.signo * self.fz
        e = self.estado

        if e == BAJANDO:
            if self.z_inicio - p[2] > self.baj_max:
                self.abortar(f'sin contacto tras bajar {self.baj_max*1000:.0f} mm')
                return
            self.enviar(vz=-self.v_baj)

        elif e == ESTABILIZANDO:
            _, vz = ut.ley_seguimiento(f, self.f_ref, self.kp, self.bm, 0.0, self.e_par, 0.0,
                                       self.vz_max)
            self.enviar(vz=vz)
            if abs(f - self.f_ref) > 0.3:
                self.t_ok = ahora
            elif ahora - self.t_ok > 0.5:
                self.p_inicio = p.copy()
                if self.puntos_rel is not None:
                    # Ruta absoluta = punto de contacto + desplazamientos relativos
                    self.ruta = [self.p_inicio[:2] + q for q in self.puntos_rel]
                    self.idx = 0                    # punto al que se dirige
                    self.s_acum = 0.0               # recorrido total en XY
                    self.p_prev = p[:2].copy()
                self.cambiar_estado(SIGUIENDO)
            if ahora - self.t_estado > 5.0:
                self.abortar('no se estabiliza la fuerza en 5 s')
            if abs(p[2] - self.z_contacto) > self.lim_z:
                self.abortar('se salió de limite_z estabilizando')

        elif e == SIGUIENDO:
            resto = None
            if self.puntos_rel is not None:
                # --- Modo ruta: ir de punto en punto ---
                self.s_acum += float(np.linalg.norm(p[:2] - self.p_prev))   # recorrido total
                self.p_prev = p[:2].copy()
                s = self.s_acum
                delta = self.ruta[self.idx] - p[:2]          # vector hasta el punto objetivo
                resto = float(np.linalg.norm(delta))
                if resto < self.tol_punto:                    # punto alcanzado
                    self.get_logger().info(f'Punto {self.idx + 1}/{len(self.ruta)} alcanzado')
                    self.idx += 1
                    self.pendiente = ut.EstimadorPendiente()  # nueva dirección: pendiente desconocida
                    if self.idx >= len(self.ruta):            # era el último: parar y subir
                        self.enviar()
                        self.z_fin = p[2]
                        self.cambiar_estado(SUBIENDO)
                        return
                    delta = self.ruta[self.idx] - p[:2]
                    resto = float(np.linalg.norm(delta))
                # max(...) evita dividir por cero si dos puntos seguidos coinciden
                self.dir = delta / max(resto, 1e-6)           # dirección hacia el punto objetivo
            else:
                # Modo anterior: línea recta con direccion y distancia
                s = float(np.dot(p[:2] - self.p_inicio[:2], self.dir))
                if s >= self.distancia:
                    self.enviar()
                    self.z_fin = p[2]
                    self.cambiar_estado(SUBIENDO)
                    return

            if abs(p[2] - self.z_contacto) > self.lim_z:
                self.abortar(f'altura fuera de ±{self.lim_z*1000:.0f} mm respecto al contacto')
                return
            self.pendiente.agregar(s, p[2])
            v, vz = ut.ley_seguimiento(f, self.f_ref, self.kp, self.bm, self.v_av, self.e_par,
                                       self.pendiente.pendiente(), self.vz_max)
            if resto is not None:
                v = min(v, 2.0 * resto)                # frena al acercarse al punto (1 mm/s a 0.5 mm)
            self.enviar(self.dir * v, vz)
            self.registro.append([ahora - self.t0, s, p[0], p[1], p[2], f, v, vz])
            if ahora - self.t_log > 0.5:
                self.t_log = ahora
                self.get_logger().info(f's = {s*1000:5.1f} mm | F = {f:4.2f} N | '
                                       f'dz = {(p[2]-self.z_contacto)*1000:+5.2f} mm | '
                                       f'pend = {self.pendiente.pendiente():+.2f}')
                self.publicar_nube()

        elif e == SUBIENDO:
            if p[2] - self.z_fin >= self.subida:
                self.get_logger().info('Recorrido completado.')
                self.finalizar()
            else:
                self.enviar(vz=self.v_sub)

        elif e == ABORTANDO:
            if p[2] - self.z_aborto >= 0.005 or ahora - self.t_estado > 3.0:
                self.finalizar()
            else:
                self.enviar(vz=self.v_sub)

    # ------------------------------------------------------------------ controladores
    def controladores(self):
        res = self.esperar(self.cli_lista.call_async(ListControllers.Request()), 5,
                           'list_controllers')
        return {c.name: c.state for c in res.controller}

    def switch(self, activar, desactivar):
        req = SwitchController.Request()
        req.activate_controllers = activar
        req.deactivate_controllers = desactivar
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = True
        req.timeout = DurationMsg(sec=3)
        res = self.esperar(self.cli_switch.call_async(req), 5, 'switch_controller')
        return res.ok

    def preparar(self):
        self.get_logger().info('Esperando TF, sensor y controller_manager...')
        for cli in (self.cli_lista, self.cli_switch, self.cli_cero):
            if not cli.wait_for_service(timeout_sec=10):
                raise RuntimeError(f'No responde {cli.srv_name}')
        t0 = time.monotonic()
        while True:
            try:
                p, R = self.punta()
                break
            except tf2_ros.TransformException:
                if time.monotonic() - t0 > 10:
                    raise RuntimeError(f'No hay TF {self.frame_base} -> {self.frame_brida}')
                time.sleep(0.1)
        while self.t_fuerza is None:
            if time.monotonic() - t0 > 10:
                raise RuntimeError('No llegan mensajes de fuerza')
            time.sleep(0.05)
        eje = R @ np.array([0, 0, 1.0])
        if eje[2] > -0.95:
            self.get_logger().warn(f'El palo no está vertical (eje Z herramienta = {eje.round(2)})')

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
        time.sleep(0.6)
        if abs(self.fz) > 0.5 * self.f_cont:
            raise RuntimeError(f'Tras poner a cero la fuerza Z sigue en {self.fz:.2f} N: '
                               '¿está tocando algo o vibrando?')

        # 2) cambiar a control por velocidad cartesiana
        self.controladores_previos = [c for c in ('scaled_joint_trajectory_controller',
                                                  'joint_trajectory_controller')
                                      if estados.get(c) == 'active']
        self.enviar()  # el primer comando que vea el twist_controller será cero
        if estados.get('twist_controller') != 'active':
            if not self.switch(['twist_controller'], self.controladores_previos):
                raise RuntimeError('No se pudo activar twist_controller')
        time.sleep(0.2)
        self.get_logger().info('twist_controller activo.')

        self.z_inicio = p[2]
        self.z_actual = p[2]
        self.t0 = time.monotonic()
        self.cambiar_estado(BAJANDO)
        self.activo = True
        self.create_timer(self.dt, self.bucle, callback_group=self.grupo_ctrl)

    def restaurar(self):
        self.activo = False
        self.parar()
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

    # ------------------------------------------------------------------ salida
    def publicar_nube(self):
        if not self.registro:
            return
        h = Header()
        h.frame_id = self.frame_base
        h.stamp = self.get_clock().now().to_msg()
        pts = [r[2:5] for r in self.registro[::5]]
        self.pub_nube.publish(point_cloud2.create_cloud_xyz32(h, pts))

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
        fuerzas = np.array([r[5] for r in self.registro])
        z = np.array([r[4] for r in self.registro])
        self.get_logger().info(
            f'Guardado {base}.csv/.ply ({len(self.registro)} muestras, frame {self.frame_base}). '
            f'Fuerza: media {fuerzas.mean():.2f} N, máx {fuerzas.max():.2f} N, '
            f'mín {fuerzas.min():.2f} N. Variación de altura: {np.ptp(z)*1000:.2f} mm')


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    nodo = SeguidorSuperficie()
    ejecutor = MultiThreadedExecutor()
    ejecutor.add_node(nodo)
    threading.Thread(target=ejecutor.spin, daemon=True).start()
    try:
        nodo.preparar()
        while not nodo.terminado.wait(0.1):
            pass
        if nodo.motivo:
            nodo.get_logger().warn(f'Terminado con aborto: {nodo.motivo}')
    except KeyboardInterrupt:
        nodo.get_logger().warn('Interrumpido por el usuario: parando.')
    except Exception as e:  # noqa: BLE001
        nodo.get_logger().error(str(e))
    finally:
        nodo.restaurar()
        nodo.guardar()
        nodo.publicar_nube()
        time.sleep(0.3)
        ejecutor.shutdown()
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
