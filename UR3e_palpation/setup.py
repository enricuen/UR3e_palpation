from glob import glob

from setuptools import find_packages, setup

paquete = 'palpado_ur'

setup(
    name=paquete,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + paquete]),
        ('share/' + paquete, ['package.xml']),
        ('share/' + paquete + '/launch', glob('launch/*.py')),
        ('share/' + paquete + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='MRU laboratorio',
    maintainer_email='todo@todo.com',
    description='Palpado táctil con UR3e y nube de puntos 3D',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'palpador = palpado_ur.palpador:main',
            'ver_nube = palpado_ur.ver_nube:main',
            'prueba_contacto = palpado_ur.prueba_contacto:main',
            'seguir_superficie = palpado_ur.seguir_superficie:main',
        ],
    },
)
