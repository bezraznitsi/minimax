import math
import os
from collections import deque

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

plt.style.use("bmh")
torch.manual_seed(101)


class ProcessBufferMDP:
    """
    Модель минимаксного управления буфером процессов в ОС.
    s in [0..N-1]: текущая длина очереди процессов.
    a in [0..M-1]: режим обработки CPU (сколько процессов снять за такт).
    w in [0..K-1]: сценарий притока новых процессов (простой / норма / пик).
    """
    def __init__(self, n_states=10, n_actions=4, n_scenarios=3, gamma=0.82):
        self.n_states = n_states
        self.n_actions = n_actions
        self.n_scenarios = n_scenarios
        self.gamma = gamma

        self.costs = torch.zeros(n_states, n_actions, n_scenarios)
        self.next_state = torch.zeros(n_states, n_actions, n_scenarios, dtype=torch.long)

        arrivals = [0, 1, 3]
        for s in range(n_states):
            for a in range(n_actions):
                for w in range(n_scenarios):
                    raw_next = max(0, s - a) + arrivals[w]
                    overflow = max(0, raw_next - (n_states - 1))
                    ns = min(n_states - 1, raw_next)

                    # Издержки: ожидание в очереди + затраты CPU + штраф за переполнение
                    cost = 0.18 * s + 0.35 * (a ** 1.35) + 1.5 * overflow + 0.12 * w
                    self.costs[s, a, w] = cost
                    self.next_state[s, a, w] = ns


# --- Точный Беллман и Soft DP (LSE) ---

def exact_bellman_step(prob: ProcessBufferMDP, v: torch.Tensor) -> torch.Tensor:
    q_saw = prob.costs + prob.gamma * v[prob.next_state]
    return q_saw.max(dim=2).values.min(dim=1).values


def solve_exact_bellman(prob: ProcessBufferMDP, tol=1e-7, max_iter=600):
    v = torch.zeros(prob.n_states)
    for it in range(1, max_iter + 1):
        v_next = exact_bellman_step(prob, v)
        if (v_next - v).abs().max().item() < tol:
            return v_next, it
        v = v_next
    return v, max_iter


def soft_bellman_step(prob: ProcessBufferMDP, v: torch.Tensor, beta: float) -> torch.Tensor:
    q_saw = prob.costs + prob.gamma * v[prob.next_state]
    q_sa = torch.logsumexp(beta * q_saw, dim=2) / beta
    return -torch.logsumexp(-beta * q_sa, dim=1) / beta


def solve_soft_dp(prob: ProcessBufferMDP, beta: float, steps: int) -> torch.Tensor:
    v = torch.zeros(prob.n_states)
    for _ in range(steps):
        v = soft_bellman_step(prob, v, beta)
    return v


def extract_policy(prob: ProcessBufferMDP, v: torch.Tensor) -> torch.Tensor:
    q_saw = prob.costs + prob.gamma * v[prob.next_state]
    return q_saw.max(dim=2).values.argmin(dim=1)


def lse_bellman_loss(prob: ProcessBufferMDP, v: torch.Tensor, beta: float) -> torch.Tensor:
    v_next = soft_bellman_step(prob, v, beta)
    return 0.5 * torch.mean((v - v_next) ** 2)


# --- Проверка эквивалентности Soft Hopfield и Self-Attention ---

def verify_hopfield_attention():
    torch.manual_seed(21)
    d, m = 10, 7
    X = torch.randn(d, m, dtype=torch.float64)
    xi = torch.randn(d, dtype=torch.float64)
    beta = 1.0 / math.sqrt(d)

    def energy(state):
        return (-torch.logsumexp(beta * (X.T @ state), dim=0) / beta + 0.5 * torch.dot(state, state)).item()

    e0 = energy(xi)
    xi_hopf = X @ torch.softmax(beta * (X.T @ xi), dim=0)
    e1 = energy(xi_hopf)

    Q = xi.unsqueeze(0)
    K = V = X.T
    xi_attn = (torch.softmax(beta * (Q @ K.T), dim=-1) @ V).squeeze(0)

    diff = (xi_hopf - xi_attn).abs().max().item()
    print(f"[Тест Soft Hopfield == Attention] max_diff = {diff:.2e} | Энергия: {e0:.4f} -> {e1:.4f}")


# --- Свёрточный градиентный спуск Есаулова (CGD) ---

class EsaulovCGD(torch.optim.Optimizer):
    """Скользящая 1D-свёртка окна последних W градиентов с гауссовым ядром."""
    def __init__(self, params, lr=0.1, window=5, sigma=1.5):
        super().__init__(params, dict(lr=lr, window=window, sigma=sigma))
        raw = torch.tensor([math.exp(-0.5 * (i / sigma) ** 2) for i in range(window)])
        self.kernel = raw / raw.sum()

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, w_size = group["lr"], group["window"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = deque(maxlen=w_size)
                st["buf"].appendleft(p.grad.detach().clone())

                buf = st["buf"]
                weights = self.kernel[:len(buf)]
                weights = weights / weights.sum()

                g_conv = torch.zeros_like(p.grad)
                for wk, gk in zip(weights, buf):
                    g_conv.add_(gk, alpha=wk.item())
                p.add_(g_conv, alpha=-lr)


# --- Weight-tied Transformer для приближённого решения ДП ---

class MinimaxTransformer(nn.Module):
    """Слои внимания с разделяемыми весами (аналог L итераций Soft DP)."""
    def __init__(self, in_dim=4, d_model=16, n_layers=4):
        super().__init__()
        self.n_layers = n_layers
        self.scale = 1.0 / math.sqrt(d_model)

        self.in_proj = nn.Linear(in_dim, d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.bias_scale = nn.Parameter(torch.tensor(1.0))

        self.ff1 = nn.Linear(d_model, d_model)
        self.ff2 = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, 1)

    @staticmethod
    def build_features(prob: ProcessBufferMDP):
        c_worst = prob.costs.max(dim=2).values
        s_norm = torch.linspace(0.0, 1.0, prob.n_states).unsqueeze(1)
        x = torch.cat([
            c_worst.min(dim=1, keepdim=True).values,
            c_worst.mean(dim=1, keepdim=True),
            c_worst.max(dim=1, keepdim=True).values,
            s_norm,
        ], dim=1)

        N = prob.n_states
        bias = torch.full((N, N), -2.0)
        for s in range(N):
            for a in range(prob.n_actions):
                for w in range(prob.n_scenarios):
                    ns = prob.next_state[s, a, w].item()
                    val = -prob.costs[s, a, w].item()
                    if val > bias[s, ns]:
                        bias[s, ns] = val
        bias = (bias - bias.mean()) / (bias.std() + 1e-8)
        return x, bias

    def forward(self, x, bias):
        h = torch.tanh(self.in_proj(x))
        attn_weights = None
        for _ in range(self.n_layers):
            q, k, v = self.w_q(h), self.w_k(h), self.w_v(h)
            scores = self.scale * (q @ k.T) + self.bias_scale * bias
            attn_weights = torch.softmax(scores, dim=-1)
            h = h + 0.5 * self.w_o(attn_weights @ v)
            h = h + 0.5 * self.ff2(torch.tanh(self.ff1(h)))
        return self.head(h).squeeze(-1), attn_weights


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("plots", exist_ok=True)

    verify_hopfield_attention()
    prob = ProcessBufferMDP(n_states=10, n_actions=4, n_scenarios=3, gamma=0.82)
    v_exact, exact_iters = solve_exact_bellman(prob)
    pi_exact = extract_policy(prob, v_exact)

    # 1. Сходимость Soft DP по L и beta
    betas = [0.5, 1.0, 2.5, 5.0, 10.0, 20.0]
    steps_grid = [1, 3, 6, 10, 15, 25, 40]
    soft_curves = {
        b: [(solve_soft_dp(prob, b, L) - v_exact).abs().max().item() for L in steps_grid]
        for b in betas
    }

    b_range = torch.linspace(0.5, 25.0, 35)
    emp_err = [(solve_soft_dp(prob, b.item(), 70) - v_exact).abs().max().item() for b in b_range]
    log_mk = math.log(prob.n_actions) + math.log(prob.n_scenarios)
    theo_err = [log_mk / (b.item() * (1.0 - prob.gamma)) for b in b_range]

    # 2. Прямая LSE-оптимизация уравнения Беллмана (GD vs Есаулов CGD)
    beta_opt = 10.0
    v_gd = nn.Parameter(torch.zeros(prob.n_states))
    v_cgd = nn.Parameter(torch.zeros(prob.n_states))
    opt_gd = torch.optim.SGD([v_gd], lr=12.0)
    opt_cgd = EsaulovCGD([v_cgd], lr=12.0, window=5, sigma=1.6)

    loss_gd_dir, loss_cgd_dir = [], []
    for _ in range(300):
        opt_gd.zero_grad()
        l1 = lse_bellman_loss(prob, v_gd, beta_opt)
        l1.backward()
        opt_gd.step()
        loss_gd_dir.append(l1.item())

        opt_cgd.zero_grad()
        l2 = lse_bellman_loss(prob, v_cgd, beta_opt)
        l2.backward()
        opt_cgd.step()
        loss_cgd_dir.append(l2.item())

    # 3. Обучение MinimaxTransformer без учителя (по LSE-невязке)
    x_in, bias_in = MinimaxTransformer.build_features(prob)

    def train_net(use_esaulov: bool, epochs=600):
        torch.manual_seed(7)
        net = MinimaxTransformer(in_dim=4, d_model=16, n_layers=4)
        opt = (
            EsaulovCGD(net.parameters(), lr=0.25, window=5, sigma=1.5)
            if use_esaulov
            else torch.optim.SGD(net.parameters(), lr=0.25)
        )
        hist = []
        for _ in range(epochs):
            opt.zero_grad()
            v_hat, _ = net(x_in, bias_in)
            loss = lse_bellman_loss(prob, v_hat, beta=beta_opt)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=10.0)
            opt.step()
            hist.append(loss.item())
        return net, hist

    net_gd, hist_gd = train_net(use_esaulov=False)
    net_cgd, hist_cgd = train_net(use_esaulov=True)

    with torch.no_grad():
        v_tr_gd, _ = net_gd(x_in, bias_in)
        v_tr_cgd, attn_last = net_cgd(x_in, bias_in)
        v_soft20 = solve_soft_dp(prob, beta=beta_opt, steps=20)

    pi_tr = extract_policy(prob, v_tr_cgd)
    match_pct = (pi_tr == pi_exact).float().mean().item() * 100.0

    # Сводная таблица в консоль
    print("\n" + "=" * 68)
    print(f"{'Метод':<32} | {'LSE-невязка':<12} | {'MAE к V*':<10} | {'Политика'}")
    print("-" * 68)
    print(f"{'Точный Беллман (' + str(exact_iters) + ' ит.)':<32} | {'0.00e+00':<12} | {'0.0000':<10} | 100.0%")
    print(
        f"{'Soft DP (beta=10, L=20)':<32} | {'-':<12} | {(v_soft20 - v_exact).abs().mean().item():<10.4f} | "
        f"{(extract_policy(prob, v_soft20) == pi_exact).float().mean().item() * 100:.1f}%"
    )
    print(
        f"{'Transformer + GD':<32} | {hist_gd[-1]:<12.2e} | {(v_tr_gd - v_exact).abs().mean().item():<10.4f} | "
        f"{(extract_policy(prob, v_tr_gd) == pi_exact).float().mean().item() * 100:.1f}%"
    )
    print(
        f"{'Transformer + Есаулов CGD':<32} | {hist_cgd[-1]:<12.2e} | {(v_tr_cgd - v_exact).abs().mean().item():<10.4f} | "
        f"{match_pct:.1f}%"
    )
    print("=" * 68)

    # Дашборд 1 (2x2): Soft DP и сравнение оптимизаторов
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Анализ Soft DP (LSE) и свёрточного градиентного спуска Есаулова", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    for b, errs in soft_curves.items():
        ax.plot(steps_grid, errs, marker="o", ms=4, label=f"β={b}")
    ax.set_yscale("log")
    ax.set_title("Сходимость Soft DP по числу приближений L")
    ax.set_xlabel("Число шагов L")
    ax.set_ylabel("Макс. ошибка ||V_β^(L) - V*||_∞")
    ax.legend(ncol=2, fontsize=8)

    ax = axes[0, 1]
    ax.plot(b_range, emp_err, color="#008080", lw=2.2, label="Фактическая ошибка")
    ax.plot(b_range, theo_err, "--", color="#c0392b", lw=2, label="Теорет. граница")
    ax.set_yscale("log")
    ax.set_title("Точность LSE-сглаживания от параметра β")
    ax.set_xlabel("Параметр β")
    ax.set_ylabel("Ошибка аппроксимации")
    ax.legend()

    ax = axes[1, 0]
    ax.plot(loss_gd_dir, color="#2c3e50", lw=1.6, label="Обычный GD")
    ax.plot(loss_cgd_dir, color="#d35400", lw=2.0, label="Есаулов CGD (W=5)")
    ax.set_yscale("log")
    ax.set_title("Прямая минимизация LSE-невязки Беллмана")
    ax.set_xlabel("Итерация")
    ax.set_ylabel("LSE-невязка")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(hist_gd, color="#2c3e50", lw=1.6, label="Transformer + GD")
    ax.plot(hist_cgd, color="#d35400", lw=2.0, label="Transformer + Есаулов CGD")
    ax.set_yscale("log")
    ax.set_title("Обучение MinimaxTransformer (без учителя)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("LSE-невязка")
    ax.legend()

    plt.tight_layout()
    plt.savefig("plots/experiment_dashboard.png", dpi=150)
    plt.close()

    # График 2: Функция ценности V(s) и матрица Attention (Soft Hopfield)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    states = range(prob.n_states)

    ax1.plot(states, v_exact.numpy(), "o-", color="#2c3e50", lw=2.2, label="Точный Беллман V*(s)")
    ax1.plot(states, v_soft20.numpy(), "s--", color="#008080", lw=1.8, label="Soft DP (β=10, L=20)")
    ax1.plot(states, v_tr_cgd.numpy(), "^:", color="#d35400", lw=2.2, label="MinimaxTransformer (CGD)")
    ax1.set_title("Оценка издержек по состояниям очереди V(s)")
    ax1.set_xlabel("Уровень загрузки буфера s")
    ax1.set_ylabel("Минимаксная функция ценности V(s)")
    ax1.legend()

    im = ax2.imshow(attn_last.numpy(), cmap="magma", aspect="auto")
    ax2.set_title("Матрица внимания (Soft Hopfield, слой L)")
    ax2.set_xlabel("Состояние-ключ s'")
    ax2.set_ylabel("Состояние-запрос s")
    plt.colorbar(im, ax=ax2)

    plt.tight_layout()
    plt.savefig("plots/attention_and_values.png", dpi=150)
    plt.close()

    print("\nГрафики сохранены в папку ./plots/")


if __name__ == "__main__":
    main()