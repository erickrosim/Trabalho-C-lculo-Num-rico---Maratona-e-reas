import math
import time
from typing import Callable, Tuple

# Tentativa de importar numpy e scipy.
# numpy acelera certas integrações e o scipy, caso exista, é usado como referência (quad).
try:
    import numpy as np
except Exception:
    np = None

try:
    from scipy import integrate
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

# ---------------------------
# Métodos Numéricos
# ---------------------------

def simpson(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    """
    Regra de Simpson 1/3 com n subintervalos (n precisa ser par).
    """
    if n % 2 == 1:
        raise ValueError("n deve ser par em simpson()")

    h = (b - a) / n
    s = f(a) + f(b)

    for i in range(1, n):
        x = a + i * h
        coef = 4 if i % 2 == 1 else 2
        s += coef * f(x)

    return s * h / 3.0


def _simpson_one(f, a, b):
    """
    Aplicação única da regra de Simpson no intervalo [a,b].
    Usado internamente pelo método adaptativo.
    """
    m = 0.5 * (a + b)
    return (b - a) * (f(a) + 4 * f(m) + f(b)) / 6.0


def adaptive_simpson(f: Callable[[float], float], a: float, b: float, eps: float, max_recursion_depth=20) -> float:
    """
    Implementação da regra de Simpson adaptativa.
    Refina mais onde a função muda rápido e menos onde é suave.
    """

    def _rec(f, a, b, eps, S, fa, fb, fm, depth):
        m = 0.5 * (a + b)
        lm = 0.5 * (a + m)
        rm = 0.5 * (m + b)

        flm = f(lm)
        frm = f(rm)

        S_left = (m - a) * (fa + 4 * flm + fm) / 6.0
        S_right = (b - m) * (fm + 4 * frm + fb) / 6.0

        # Critério de parada baseado no erro estimado
        if depth <= 0 or abs(S_left + S_right - S) <= 15 * eps:
            # Compensação do erro (Richardson)
            return S_left + S_right + (S_left + S_right - S) / 15.0

        # Refinamento recursivo
        return (_rec(f, a, m, eps/2, S_left, fa, fm, flm, depth-1) +
                _rec(f, m, b, eps/2, S_right, fm, fb, frm, depth-1))

    fa = f(a)
    fb = f(b)
    m = 0.5 * (a + b)
    fm = f(m)

    S = (b - a) * (fa + 4 * fm + fb) / 6.0

    return _rec(f, a, b, eps, S, fa, fb, fm, max_recursion_depth)

# ---------------------------
# Funções utilitárias
# ---------------------------

def time_func(func: Callable, *args, repeats=10, **kwargs):
    """
    Mede o tempo médio de execução de uma função.
    Retorna (tempo_médio, resultado_da_primeira_execução).
    """
    times = []
    result = None
    for i in range(repeats):
        t0 = time.perf_counter()
        r = func(*args, **kwargs)
        t1 = time.perf_counter()

        times.append(t1 - t0)
        if i == 0:
            result = r

    return sum(times) / len(times), result


def numeric_reference(f: Callable[[float], float], a: float, b: float) -> float:
    """
    Computa um valor de referência bem preciso:
    - usa scipy.quad se estiver disponível,
    - senão usa integração bem refinada como fallback.
    """
    if SCIPY_AVAILABLE:
        val, _ = integrate.quad(f, a, b, epsabs=1e-12, epsrel=1e-12, limit=200)
        return val

    # Se não há scipy, usa um fallback baseado em muitas subdivisões.
    if np is None:
        N = 500000
        h = (b - a) / N
        s = 0.0
        for i in range(N + 1):
            x = a + i * h
            coef = 1
            if 0 < i < N:
                coef = 4 if i % 2 == 1 else 2
            s += coef * f(x)
        return s * h / 3.0

    # Versão vetorizada com numpy
    N = 500000
    x = np.linspace(a, b, N + 1)
    y = np.vectorize(f)(x)

    if N % 2 == 1:  # garantir que N seja par
        N -= 1
        x = x[:N + 1]
        y = y[:N + 1]

    h = (b - a) / N
    S = y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()
    return S * h / 3.0

# ---------------------------
# Problemas de Teste
# ---------------------------

def area_between_curves_test():
    """
    Área entre y = sin(x) e y = cos(x) entre os pontos de interseção.
    """
    y1 = lambda x: math.sin(x)
    y2 = lambda x: math.cos(x)
    f = lambda x: abs(y1(x) - y2(x))

    # sin(x) = cos(x) => tan(x) = 1 => x = pi/4 + k*pi
    a = math.pi/4
    b = 5 * math.pi/4

    return f, a, b


def circle_intersection_test(r1=1.0, r2=1.0, d=1.0):
    """
    Cálculo da área de interseção entre dois círculos via integração vertical.
    """

    def vertical_overlap_length(x):
        def y_extent_circle1(x):
            val = r1*r1 - x*x
            return math.sqrt(val) if val >= 0 else 0

        def y_extent_circle2(x):
            val = r2*r2 - (x - d)**2
            return math.sqrt(val) if val >= 0 else 0

        top1 = y_extent_circle1(x)
        top2 = y_extent_circle2(x)
        bot1 = -top1
        bot2 = -top2

        top = min(top1, top2)
        bot = max(bot1, bot2)

        return max(0.0, top - bot)

    a = max(-r1, d - r2)
    b = min(r1, d + r2)

    return vertical_overlap_length, a, b


def implicit_region_test():
    """
    Área da região x^4 + y^4 <= 1.
    Para cada x, calculamos o intervalo vertical permitido.
    """
    f = lambda x: 2.0 * ((1.0 - x**4)**0.25) if abs(x) <= 1.0 else 0.0
    return f, -1.0, 1.0

# ---------------------------
# Execução dos testes
# ---------------------------

def run_test_case(name: str, f: Callable[[float], float], a: float, b: float,
                  simpson_n=1000, eps=1e-8):

    print(f"--- Teste: {name} ---")

    ref = numeric_reference(f, a, b)
    print(f"Referência (alta precisão): {ref:.12f}")

    # Método de Simpson com n fixo
    if simpson_n % 2 == 1:
        simpson_n += 1

    t_simpson, res_simpson = time_func(simpson, f, a, b, simpson_n, repeats=10)
    err_simpson = abs(res_simpson - ref)

    print(f"Simpson fixo (n={simpson_n}): {res_simpson:.12f}, erro={err_simpson:.3e}, tempo={t_simpson:.6f}s")

    # Simpson adaptativo
    t_adapt, res_adapt = time_func(adaptive_simpson, f, a, b, eps, repeats=10)
    err_adapt = abs(res_adapt - ref)

    print(f"Simpson adaptativo (eps={eps}): {res_adapt:.12f}, erro={err_adapt:.3e}, tempo={t_adapt:.6f}s\n")


def main():
    SIMPSON_N = 2000
    EPS = 1e-8

    f1, a1, b1 = area_between_curves_test()
    run_test_case("Área entre sin(x) e cos(x)", f1, a1, b1, simpson_n=SIMPSON_N, eps=EPS)

    d = 0.8
    f2, a2, b2 = circle_intersection_test(r1=1.0, r2=1.0, d=d)
    run_test_case(f"Interseção de círculos (r=1, d={d})", f2, a2, b2, simpson_n=SIMPSON_N, eps=EPS)

    f3, a3, b3 = implicit_region_test()
    run_test_case("Região implícita x^4 + y^4 <= 1", f3, a3, b3, simpson_n=SIMPSON_N, eps=EPS)


if __name__ == "__main__":
    main()
