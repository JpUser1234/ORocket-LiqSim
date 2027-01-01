# Modelos CAD

- `demo/motor_demo_fusionado.step`: el motor de prueba del programa. Es la cámara, la brida, la tobera y el inyector del **Mojave Sphinx**, de
  [Half Cat Rocketry](https://www.halfcatrocketry.com), colocados y fusionados en un solo sólido con `src/geometry/demo_motor_fusionado.py`.
  El diseño es de Half Cat Rocketry (© 2024), publicado bajo la GPL versión 3 o posterior; este archivo derivado lleva la misma licencia.
- `demo/motor_refrigerado.step`: un motor sencillo con camisa de refrigeración, dibujado con `src/geometry/demo_motor_refrigerado.py` para las pruebas.

Las piezas originales no están en el repositorio. `src/geometry/leer_step.py` y los dibujos del CAD las buscan en `cad/Machined Components - R01/STEP/`:
descárgalas de la página de Half Cat Rocketry si quieres rehacer el ensamble. El programa no las necesita.
