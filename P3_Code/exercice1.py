import random
import copy

# --- Configuración del escenario (coordenadas (columna, fila) como en el enunciado) ---
COLS, ROWS = 4, 3
START = (1, 1)
GOAL = (4, 3)
OBSTACLE = (2, 2)

ACTIONS = {
    "UP":    (0, 1),
    "DOWN":  (0, -1),
    "LEFT":  (-1, 0),
    "RIGHT": (1, 0),
}

# Recompensas del apartado 1b (distancia a la meta)
DISTANCE_REWARDS = {
    (1, 3): -3, (2, 3): -2, (3, 3): -1, (4, 3): 100,
    (1, 2): -4,             (3, 2): -2, (4, 2): -1,
    (1, 1): -5, (2, 1): -4, (3, 1): -3, (4, 1): -2,
}


def get_all_states():
    return [
        (c, r)
        for c in range(1, COLS + 1)
        for r in range(1, ROWS + 1)
        if (c, r) != OBSTACLE
    ]


def get_valid_actions(state):
    """Devuelve las acciones posibles desde un estado sin salir del mapa ni chocar con el obstáculo."""
    if state == GOAL:
        return []
    c, r = state
    valid = []
    for name, (dc, dr) in ACTIONS.items():
        nc, nr = c + dc, r + dr
        if 1 <= nc <= COLS and 1 <= nr <= ROWS and (nc, nr) != OBSTACLE:
            valid.append(name)
    return valid


def step(state, intended_action, stochastic=False, success_prob=0.99):
    """Ejecuta una acción. Si stochastic=True, aplica la lógica del drunken sailor."""
    valid_actions = get_valid_actions(state)
    action = intended_action

    if stochastic and len(valid_actions) > 1:
        if random.random() > success_prob:
            other_actions = [a for a in valid_actions if a != intended_action]
            action = random.choice(other_actions)

    dc, dr = ACTIONS[action]
    next_state = (state[0] + dc, state[1] + dr)
    return next_state, action


def reward_basic(next_state):
    """Apartado 1a: -1 en cualquier casilla, +100 en la meta."""
    return 100 if next_state == GOAL else -1


def reward_distance(next_state):
    """Apartado 1b: recompensa según la tabla de distancias del enunciado."""
    return DISTANCE_REWARDS[next_state]


def init_q_table():
    Q = {}
    for s in get_all_states():
        Q[s] = {a: 0.0 for a in get_valid_actions(s)}
    return Q


def choose_action(Q, state, epsilon):
    """Política epsilon-greedy."""
    valid_actions = get_valid_actions(state)
    if random.random() < epsilon:
        return random.choice(valid_actions)
    max_q = max(Q[state].values())
    best_actions = [a for a, q in Q[state].items() if q == max_q]
    return random.choice(best_actions)


def q_learning(
    reward_fn,
    alpha=0.1,
    gamma=0.9,
    epsilon=0.2,
    stochastic=False,
    success_prob=0.99,
    max_episodes=5000,
    tol=1e-4,
    patience=20,
):
    """
    Entrena Q-learning hasta convergencia.
    Criterio de convergencia: el cambio máximo en Q durante un episodio es < tol
    durante 'patience' episodios consecutivos.
    """
    Q = init_q_table()
    history = [(0, copy.deepcopy(Q))]  # Guardamos snapshots para sacar inicial, 2 intermedias y final
    stable_episodes = 0
    converged_episode = max_episodes

    for ep in range(1, max_episodes + 1):
        state = START
        max_delta = 0.0

        while state != GOAL:
            action = choose_action(Q, state, epsilon)
            next_state, _ = step(state, action, stochastic=stochastic, success_prob=success_prob)
            r = reward_fn(next_state)

            max_next_q = 0.0 if next_state == GOAL else max(Q[next_state].values())
            old_q = Q[state][action]
            new_q = old_q + alpha * (r + gamma * max_next_q - old_q)
            Q[state][action] = new_q

            max_delta = max(max_delta, abs(new_q - old_q))
            state = next_state

        history.append((ep, copy.deepcopy(Q)))

        if max_delta < tol:
            stable_episodes += 1
            if stable_episodes >= patience:
                converged_episode = ep
                break
        else:
            stable_episodes = 0

    # Seleccionar 4 tablas: inicial, dos intermedias (~25% y ~60%) y final
    idx1 = max(1, len(history) // 4)
    idx2 = max(2, (len(history) * 3) // 5)
    snapshots = [
        history[0],
        history[min(idx1, len(history) - 1)],
        history[min(idx2, len(history) - 1)],
        history[-1],
    ]
    return Q, converged_episode, snapshots


def extract_optimal_path(Q, max_steps=50):
    """Extrae la secuencia óptima de acciones y estados siguiendo argmax Q(s, a)."""
    state = START
    path_states = [state]
    path_actions = []

    for _ in range(max_steps):
        if state == GOAL:
            break
        best_action = max(Q[state], key=Q[state].get)
        path_actions.append(best_action)
        dc, dr = ACTIONS[best_action]
        state = (state[0] + dc, state[1] + dr)
        path_states.append(state)

    return path_actions, path_states


def print_q_table(Q, title="Q-Table"):
    print(f"\n=== {title} ===")
    print(f"{'Estado':<10} {'UP':>9} {'DOWN':>9} {'LEFT':>9} {'RIGHT':>9}")
    print("-" * 50)
    for r in range(ROWS, 0, -1):
        for c in range(1, COLS + 1):
            s = (c, r)
            if s == OBSTACLE or s == GOAL:
                continue
            vals = [f"{Q[s][a]:9.2f}" if a in Q[s] else f"{'---':>9}" for a in ["UP", "DOWN", "LEFT", "RIGHT"]]
            print(f"{str(s):<10} " + " ".join(vals))


def run_experiment(name, reward_fn, alpha, gamma, epsilon, stochastic=False):
    print("\n" + "=" * 60)
    print(f"EXPERIMENTO: {name}")
    print(f"Parámetros: alpha={alpha}, gamma={gamma}, epsilon={epsilon}, stochastic={stochastic}")
    print("=" * 60)

    random.seed(42)
    Q, ep, snapshots = q_learning(
        reward_fn=reward_fn,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        stochastic=stochastic,
    )

    labels = ["Inicial", "Intermedia 1", "Intermedia 2", "Final"]
    for label, (snap_ep, snap_q) in zip(labels, snapshots):
        print_q_table(snap_q, f"{label} (Episodio {snap_ep})")

    actions, states = extract_optimal_path(Q)
    print(f"\nConvergencia alcanzada en el episodio: {ep}")
    print(f"Secuencia óptima de acciones: {actions}")
    print(f"Camino de estados: {states}")


if __name__ == "__main__":
    # Apartado 1a: Recompensa básica (-1 / +100), determinista
    run_experiment("1a - Recompensa básica (Determinista)", reward_basic, alpha=0.2, gamma=0.9, epsilon=0.2, stochastic=False)

    # Apartado 1b: Recompensa por distancia, determinista
    run_experiment("1b - Recompensa por distancia (Determinista)", reward_distance, alpha=0.2, gamma=0.9, epsilon=0.2, stochastic=False)

    # Apartado 1c: Drunken sailor (99% éxito, 1% aleatorio)
    run_experiment("1c - Drunken Sailor (Estocástico 99%)", reward_basic, alpha=0.1, gamma=0.9, epsilon=0.2, stochastic=True)