# Práctica 1 – Problema de Planificación de Tareas Multiobjetivo

**Curso:** Tópicos Avanzados de Algoritmos Bioinspirados  
**Profesor:** Dra. Miriam Pescador Rojas

---

## Descripción

Implementación de **NSGA-II** (Non-dominated Sorting Genetic Algorithm II) para resolver el **Job Scheduling Problem** en dos variantes multiobjetivo:

| Problema | Objetivos |
|----------|-----------|
| Problema 1 | f₁ = makespan, f₂ = energía total |
| Problema 2 | f₁ = makespan, f₂ = energía total, f₃ = balance de carga |

---

## Estructura del proyecto

```
.
├── data/
│   └── input.txt          # Escenario de prueba (6 trabajos, 4 máquinas, 5 tipos de op.)
├── src/
│   ├── problem.py          # Definición del problema + simulación de planificación
│   ├── nsga2.py            # Algoritmo NSGA-II completo
│   └── visualization.py   # Gráficas: Gantt, Pareto, crowding distance
├── results/                # Generado al ejecutar main.py
│   ├── problem1/
│   └── problem2/
├── main.py                 # Punto de entrada
└── requirements.txt
```

---

## Instalación

```bash
pip install -r requirements.txt
```

---

## Uso

```bash
# Resolver ambos problemas (recomendado)
python main.py

# Solo Problema 1 (f1, f2)
python main.py --problem 1

# Solo Problema 2 (f1, f2, f3)
python main.py --problem 2

# Parámetros personalizados
python main.py --pop 100 --gen 200 --seed 42

# Ver opciones
python main.py --help
```

---

## Codificación del cromosoma

Se utiliza **codificación entera**:

```
Índice:   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18
Valor:    2   0   3   1   2   0   3   1   0   2   1   3   0   2   1   0   3   2   1
          ←──── J1 ────→ ←──── J2 ────→ ←──────── J3 ────────→ ←── J4 ──→ ←─J5─→ ←──── J6 ────→
```

- **Índice** = identificador global de operación (0-indexado)  
- **Valor**  = máquina asignada (0-indexado: M1→0, M2→1, M3→2, M4→3)
- **Tamaño del espacio de búsqueda:** 4¹⁹ ≈ 2.75 × 10¹¹

---

## Operadores genéticos

| Operador | Tipo | Justificación |
|----------|------|---------------|
| Selección | Torneo binario (comparación crowded) | Preserva diversidad y elitismo |
| Cruza | Dos puntos (p_c = 0.9) | Conserva bloques contiguos de asignación |
| Mutación | Reset aleatorio (p_m = 1/n) | Un gen cambia en promedio por individuo |

---

## Restricciones modeladas

1. **Orden de trabajo:** operación *k* de un trabajo no puede iniciar antes de que termine la operación *k-1* del mismo trabajo.
2. **FIFO por máquina:** dentro de cada máquina, las operaciones se atienden por orden de llegada de trabajos (J1 > J2 > … > J6).
3. **Asignación fija:** una vez asignada una operación a una máquina, no se reasigna.

La simulación usa **ordenamiento topológico** sobre el DAG de dependencias (job-pred ∪ machine-queue-pred) para calcular tiempos de inicio/fin de forma exacta y eficiente.

---

## Outputs generados

Por cada problema:

| Archivo | Contenido |
|---------|-----------|
| `schedule_table.txt` | Tabla de planificación (solución de mínimo makespan) |
| `gantt_makespan.png` | Diagrama de Gantt – mínimo makespan |
| `gantt_energy.png` | Diagrama de Gantt – mínima energía |
| `pareto_gen1_2_3.png` | Frentes de Pareto generaciones 1, 2 y 3 |
| `crowding_distance.png` | Ilustración del estimador de densidad (3 casos) |
| `final_pareto.png` | Frente de Pareto final |
| `convergence.png` | Curvas de convergencia f₁ y f₂ |

---

## Parámetros por defecto

| Parámetro | Valor |
|-----------|-------|
| Tamaño de población | 100 |
| Generaciones | 200 |
| Probabilidad de cruza | 0.9 |
| Probabilidad de mutación | 1/19 ≈ 0.053 |
| Semilla aleatoria | 42 |

---

## Funciones objetivo

$$f_1 = \min\left\{ \max_{j \in M} \left(\sum_{i \in j} t_{ij} \cdot x_{ij}\right) \right\}$$

$$f_2 = \min\sum_{i=1}^{k}\sum_{j=1}^{p} c_{ij} \cdot x_{ij}$$

$$f_3 = \min(W_{max} - W_{min})$$

donde $x_{ij} = 1$ si la operación $i$ se asigna a la máquina $j$.
