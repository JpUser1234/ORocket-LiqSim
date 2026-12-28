# De dónde sale cada ecuación

El programa no explica física en pantalla: sus «?» solo dicen qué poner en cada campo. Aquí está el porqué de cada relación que usa. El detalle numérico (esquema, bordes, comprobaciones) está en [`combustion/README.md`](../combustion/README.md).

## Entradas

**Velocidad de una entrada con caudal dado.** En un segundo cruza la cara un prisma de base A y altura V, o sea una masa ρ·A·V. Eso tiene que ser ṁ, así que V = ṁ/(ρ·A). Una entrada de gas usa el mismo ṁ/A con la densidad del vapor, ρ = p/(R·T), mucho menor que la del líquido: por eso entra mucho más rápido.

**Entrada a presión total.** Un gas quieto a p₀ que se acelera sin pérdidas cambia presión por velocidad: p₀ = p + ½ρV² si va lento. Con compresibilidad es la relación isentrópica, y al despejar el Mach queda M² = 2/(γ−1)·[(p₀/p)^((γ−1)/γ) − 1]. Con p₀ fija y p dada por la cámara, el caudal sale solo.

**Cono con giro.** El chorro sale inclinado α respecto al eje y V se reparte en V·cos α (axial) y V·sen α (tangencial). Sin un torque que lo frene, el momento angular por kilo se conserva: r·u_θ = R_puerto·V_puerto. Por eso u_θ crece al acercarse al eje.

## Líquidos

**Caudal de un orificio.** Bernoulli entre el tanque y el orificio: lo que baja la presión lo gana en velocidad, Δp = ½ρV², o sea V = √(2Δp/ρ). Un orificio real deja pasar solo la fracción Cd: ṁ = Cd·A·√(2ρΔp).

**Tamaño de gota.** El viento aplasta la gota con ρ_g·V² y la tensión superficial la sostiene con σ/d. Su cociente es el número de Weber, We = ρ_g·V²·d/σ. Cuando pasa de 12 la gota se rompe, así que la más grande que queda mide d = 12σ/(ρ_g·V²). Es un orden de magnitud; una medida del inyector siempre es mejor.

**Lo que se evapora solo.** Si el líquido llega más caliente que su punto de ebullición a la presión de la cámara, le sobra calor c·(T − T_eb) por kilo. Cada kilo que hierve gasta L. La fracción que hierve es c·(T − T_eb)/L.

**Grosor de la lámina.** En un inyector con giro la centrífuga pega el líquido a la pared de afuera y deja un hueco de gas en el centro. El caudal pasa por un anillo de perímetro 2πR y grosor e: ṁ = ρ·u_axial·2πR·e, de donde e = ṁ/(2πR·ρ·u_axial).

## Química

**Entalpía de un reactivo.** Se mide contra sus elementos a 298 K, que valen 0. Para un líquido es la del gas ideal a su temperatura menos el calor latente: evaporarlo cuesta energía que sale de la combustión.

**Temperatura de cámara.** El equilibrio necesita dos cosas de cada reactivo: sus átomos, que no se crean ni se destruyen, y su entalpía. En una cámara sin pérdidas los productos tienen que sumar la misma entalpía que los reactivos, y la temperatura que cumple eso es la de la cámara. Queda por debajo de lo que daría la reacción completa porque parte de los productos se disocia (CO, H₂, OH, H, O) y disociar absorbe energía.

**O/F estequiométrica.** Cada C pide 2 O (CO₂), cada par de H pide 1 O (H₂O), y se descuenta el O que ya trae el combustible: O/F_est = (2C + H/2 − O)_combustible / O_oxidante, en átomos por kilo. φ = O/F_est / O/F; si φ > 1 falta oxígeno y los productos llevan CO y H₂.

**Velocidad de la reacción en el CFD.** Un kilo de mezcla lleva s_ox = OF/(1+OF) de oxidante y s_comb = 1/(1+OF) de combustible. Manda el que se acaba primero, y se consume en un tiempo τ: ω = ρ·min(Y_ox/s_ox, Y_comb/s_comb)/τ. El equilibrio no sabe de tiempos, así que τ no sale de él: reúne lo que tardan los propelentes en mezclarse y arder. Lo que sobra de uno sigue sin quemar.

**c\*.** Se define como p₀·A_t/ṁ. En la garganta el flujo es sónico y ṁ = p₀·A_t·√(γ/(R·T₀))·(2/(γ+1))^((γ+1)/(2(γ−1))). Al despejar solo quedan γ, R y T₀: c\* depende del gas, no de la tobera. De ahí sale también p_c = ṁ·c\*/A_t: un error en el área de garganta de la malla pasa entero a la presión de cámara.

**Radiación del gas.** Solo radian de forma apreciable H₂O y CO₂; N₂, H₂ y O₂ no tienen dipolo. La emisividad depende de T y de p·L (presión parcial por longitud de haz), que mide cuántas moléculas cruza un rayo, con p_especie = x·Pc y L = 0.9·D. A presión alta las líneas se ensanchan y el gas absorbe más con el mismo p·L: esa es la corrección de presión de la correlación de Leckner.

## Flujo

**Paso de tiempo.** En un paso, ninguna onda (que viaja a la velocidad del gas más la del sonido) puede cruzar más de una celda: Δt = CFL·h/(|u| + c). Por eso afinar cuesta doble, por las celdas y por los pasos: el trabajo crece como 1/h³ en 2D y como 1/h⁴ en 3D.

**Mezcla turbulenta D_t.** Los remolinos más chicos que una celda no se resuelven, y su mezcla se modela como difusión. En un tiempo t algo se difunde L ≈ √(D_t·t), así que mezclar dos chorros separados L toma t ≈ L²/D_t. Si ese tiempo supera al que el gas pasa en la cámara, sale sin quemar y la Pc cae.

**Tiempo de llenado.** La cámara guarda una masa m = ρ·V y le entra ṁ: se renueva en τ ≈ ρ·V/ṁ. Con 300 cm³ de gas a 2 kg/m³ y 1.1 kg/s son unos 0.5 ms, y el régimen llega en unos 3τ.

**Isp.** Es el impulso por kilo de propelente, F/ṁ, dividido entre g₀ para que quede en segundos. El empuje es la cantidad de movimiento que cruza la salida más (p − p_amb)·A. Con recinto se mide en la boca de la tobera, no en el borde del recinto, donde también se contaría el aire que arrastra el chorro.

**Salida no reflejante.** Si el borde fija la presión, una onda que llega tiene que anularse ahí, y solo puede hacerlo si vuelve otra igual con el signo contrario: un eco. El borde no reflejante copia la presión del gas y la acerca poco a poco a la de ambiente, para que el promedio no se vaya. Si el gas sale supersónico no hace falta imponer nada: todas las ondas viajan hacia fuera (u > c).

**Pared con rozamiento y calor.** La capa límite mide décimas de milímetro y no cabe en una celda. En vez de resolverla se calcula cuánto calor y cuánto impulso se lleva, y se le quita a la celda pegada a la pared. El remolino que acerca gas caliente es el mismo que acerca gas rápido, así que los dos flujos van juntos: h/(ρV·c_p) ≈ τ/(ρV²). Con la corrección de Colburn, τ = h·Pr^⅔·V/c_p.

## Geometría y mallas

**Volumen de gas.** Es la caja que envuelve al motor menos el sólido, partida por las tapas. Se queda el trozo que contiene la semilla (un punto a 0.3 mm de la cara elegida, del lado sin material). Si ese trozo toca la caja, sigue conectado al exterior: hay una fuga.

**Tipo de cada cara y eje.** Salen de la forma, no de la etiqueta del CAD: plano si la normal no cambia; de revolución si todas sus rectas normales cortan una misma recta, el eje; cilindro si además el radio es constante, cono si crece en línea recta. El eje automático es la recta que cumple eso para más área.

**2D axisimétrico.** Cada celda es un anillo, de volumen 2πr·h² (Pappus). El eje es un borde de área cero (2π·r·h con r = 0), así que por él no pasa nada. Una tapa fuera del eje se reparte en un anillo del mismo radio medio: desenrollado es una tira de largo 2π·r̄ y ancho w, y w = A/(2π·r̄) conserva el área y con ella el caudal.

**2D plano.** Un prisma de fondo L. En el motor redondo el área crece con el cuadrado del radio (π·r²) y en un prisma solo con la altura (2·r·L): la relación de áreas de la tobera sale distinta, y con ella el Mach, la Pc y el empuje. L automático = V/A_corte conserva el volumen; para conservar el área de garganta, 2·r_t·L = π·r_t², o sea L = π·r_t/2.

**Cuña.** Una rebanada de 360°/k vale por el motor entero solo si al girarlo 360°/k todo lo que ve el gas queda igual: entonces lo que sale por un lado es lo mismo que entra por el otro. En θ se ponen las celdas que hagan falta para que el arco r·Δθ mida ≈ h; con un número fijo, las de junto al eje serían astillas y el paso de tiempo se iría a cero.

**3D uniforme.** Un rayo por columna cuenta cuántas veces cruza la superficie del gas; con un número impar, la celda está dentro. Son V/h³ celdas.

**3D adaptativa.** Desde cada pared se tira un rayo hasta la de enfrente; ese ancho entre las celdas pedidas es el lado de la celda ahí. Al alejarse, el lado se duplica cada 4 celdas o más, y dos vecinas difieren a lo más en un tamaño. El flujo entre una gruesa y sus 4 finas se calcula en las caras finas, así que la masa se conserva. Si la malla sigue al flujo, cada 100 pasos parte las celdas donde el salto a la vecina pasa de 12 %; partir reparte lo que había y juntar promedia, y la masa y la energía no cambian.

## Pared y refrigeración

**Calor del gas a la pared.** q = h·(T_aw − T_s). T_aw es la temperatura que toma una pared sin enfriar: el gas se frena en la capa límite y devuelve casi toda su energía cinética, T_aw = T + r·V²/(2c_p). h (Bartz) viene del tubo turbulento, Nu ∝ Re^0.8, de donde h ∝ (ρV)^0.8/D^0.2: manda la garganta, donde ρV es máximo.

**Dentro del metal.** Lo que se acumula en un trozo es lo que entra menos lo que sale: ρc·∂T/∂t = ∇·(k∇T). El calor avanza ≈ √(α·t); en acero, unos 6 mm en 7.5 s.

**Calor que recoge el líquido.** Todo el calor que cruza la pared se lo lleva la corriente: ṁ·c·ΔT = Q. Con el doble de caudal, la mitad de ΔT.

**Película del líquido.** Pegada a la pared hay una capa casi quieta de grosor δ que el calor cruza por conducción, h = k/δ. La turbulencia la adelgaza, δ ∝ 1/Re^0.8, y por eso h ∝ u^0.8: angostar el canal enfría más.

**Caída de presión.** El roce frena al líquido: Δp = f·(L/D)·ρu²/2. Angostar a la mitad duplica u: enfría 2^0.8 ≈ 1.7 veces más, y cuesta 4 veces más presión por el u² y otro tanto por el D.
