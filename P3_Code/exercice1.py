import random
import copy

# Configuració inicial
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

# Recompenses apartat B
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

# Retorna les accions possibles donat un cert estat
def get_valid_actions(state):
    if state == GOAL:
        return []
    c, r = state
    valid = []
    for name, (dc, dr) in ACTIONS.items():
        nc, nr = c + dc, r + dr
        if 1 <= nc <= COLS and 1 <= nr <= ROWS and (nc, nr) != OBSTACLE:
            valid.append(name)
    return valid

# Pren l'acció. Si stochastic = True, s'aplica drunken salior
def step(state, intended_action, stochastic=False, success_prob=0.99):
    valid_actions = get_valid_actions(state)
    action = intended_action

    if stochastic and len(valid_actions) > 1:
        if random.random() > success_prob:
            other_actions = [a for a in valid_actions if a != intended_action]
            action = random.choice(other_actions)

    dc, dr = ACTIONS[action]
    next_state = (state[0] + dc, state[1] + dr)
    return next_state, action

# Implementa la recompensa per l'apartat A
def reward_basic(next_state):
    return 100 if next_state == GOAL else -1

# Implementa la recompensa per l'apartat B
def reward_distance(next_state):
    return DISTANCE_REWARDS[next_state]


def init_q_table():
    Q = {}
    for s in get_all_states():
        Q[s] = {a: 0.0 for a in get_valid_actions(s)}
    return Q

# Pren la decisió en base a l'algorisme epsilon greedy
def choose_action(Q, state, epsilon):
    valid_actions = get_valid_actions(state)
    if random.random() < epsilon:
        return random.choice(valid_actions)
    max_q = max(Q[state].values())
    best_actions = [a for a, q in Q[state].items() if q == max_q]
    return random.choice(best_actions)

# Entrena Q-Learning fins que la millora sigui menor a la tolerància
def q_learning(reward_fn,alpha=0.1,gamma=0.9,epsilon=0.2,
               stochastic=False,success_prob=0.99,
               max_episodes=5000,tol=1e-4,patience=20,):
    
    # Inicialitzem
    Q = init_q_table()
    history = [(0, copy.deepcopy(Q))]
    stable_episodes = 0
    converged_episode = max_episodes

    for episode_number in range(1, max_episodes + 1):
        # Comencem un episodi de cerca
        state = START
        max_delta = 0.0

        # Apliquem la formula d'iteració
        while state != GOAL:
            # Triem la següent acció i estat
            action = choose_action(Q, state, epsilon)
            next_state, _ = step(state, action, stochastic=stochastic, success_prob=success_prob)
            # Recompensa del següent estat
            r = reward_fn(next_state)

            # Millor opció per l'estat següent => Q(s', a')
            max_next_q = 0.0 if next_state == GOAL else max(Q[next_state].values())

            # Apliquem la formula d'iteració
            old_q = Q[state][action]
            new_q = old_q + alpha * (r + gamma * max_next_q - old_q)
            Q[state][action] = new_q

            # Actualitzem el canvi màxim si cal i guardem el nou estat
            max_delta = max(max_delta, abs(new_q - old_q))
            state = next_state

        history.append((episode_number, copy.deepcopy(Q)))

        if max_delta < tol:
            stable_episodes += 1
            if stable_episodes >= patience:
                converged_episode = episode_number
                break
        else:
            stable_episodes = 0

    # Selecciona 4 taules: inicial, 2 intermitjos (~25% i ~60%) i final
    idx1 = max(1, len(history) // 4)
    idx2 = max(2, (len(history) * 3) // 5)
    snapshots = [
        history[0],
        history[min(idx1, len(history) - 1)],
        history[min(idx2, len(history) - 1)],
        history[-1],
    ]
    return Q, converged_episode, snapshots

# Obté el camí òptim trobat
def extract_optimal_path(Q, max_steps=50):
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

# debug

def print_action_table(rows, cols, Q):
    for i in range(rows, 0 , -1):
        for j in range(1, cols + 1):
            try:
                print(max(Q[j, i], key=Q[j, i].get).ljust(5) + " ", end= "")
            except:
                print("X".ljust(5) + " ", end = "")
        print()

def print_q_table(Q, title="Q-Table"):
    print(f"\n=== {title} ===")
    print(f"{'Estat':<10} {'UP':>9} {'DOWN':>9} {'LEFT':>9} {'RIGHT':>9}")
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
    print(f"EXPERMIENT: {name}")
    print(f"Paràmetres: alpha={alpha}, gamma={gamma}, epsilon={epsilon}, stochastic={stochastic}")
    print("=" * 60)

    random.seed(42)
    Q, ep, snapshots = q_learning(
        reward_fn=reward_fn,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        stochastic=stochastic,
    )

    labels = ["Inicial", "Intermig 1", "Intermig 2", "Final"]
    for label, (snap_ep, snap_q) in zip(labels, snapshots):
        print_q_table(snap_q, f"{label} (Iteració {snap_ep})")
        print_action_table(ROWS, COLS, snap_q)

    actions, states = extract_optimal_path(Q)
    print(f"\nConvergència trobada a l'iteració: {ep}")
    print(f"Camí d'accions òptim: {actions}")
    print(f"Camí d'estats: {states}")
    print(f"diagrama d'accions preferides segons la política obtinguda")
    print_action_table(ROWS, COLS, Q)

def find_best_parameters():
    min_ep = (2**64, 0,0,0)
    for alpha in [x/10 for x in range(5, 11)]:
        for gamma in [x/10 for x in range(1, 11)]:
            for epsilon in [x/10 for x in range(1, 6)]:
                Q, ep, snapshots = q_learning(
                    reward_fn=reward_basic,
                    alpha=alpha,
                    gamma=gamma,
                    epsilon=epsilon,
                    stochastic=True,
                )
                print(alpha, gamma, epsilon, ep, min_ep)
                min_ep = min(min_ep,(ep, alpha, gamma, epsilon) )
    return min_ep
if __name__ == "__main__":

    # Apartat A
    # i
    alpha, gamma, epsilon = 0.2, 0.9, 0.2
    run_experiment("Apartat A", reward_basic, alpha, gamma, epsilon, stochastic=False)
    # ii, iii
    # print(find_best_parameters())
    # Apartat B
    # i
    run_experiment("Apartat B", reward_distance, alpha, gamma, epsilon, stochastic=False)
    # run_experiment("Apartat C", reward_basic, alpha=0.1, gamma=0.9, epsilon=0.2, stochastic=True)