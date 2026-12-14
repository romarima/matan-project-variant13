"""Ядро вычислений для Варианта 13: метод деления пополам и оценка git bisect."""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List


def f(x: float) -> float:
    """Целевая функция варианта 13: f(x) = x^3 - x - 1."""
    return x ** 3 - x - 1.0


def df(x: float) -> float:
    """Производная целевой функции: f'(x) = 3x^2 - 1."""
    return 3.0 * (x ** 2) - 1.0


def bisection_steps(
    func: Callable[[float], float],
    a0: float,
    b0: float,
    n_steps: int,
) -> List[Dict[str, float | int | str]]:
    """Выполняет n_steps шагов метода деления пополам на отрезке [a0; b0].

    На каждом шаге k = 1..n_steps фиксируются границы [a_{k-1}; b_{k-1}],
    середина m_k = (a_{k-1} + b_{k-1}) / 2, значения функции и выбранная
    половина, образующая новый отрезок [a_k; b_k].
    """
    if a0 >= b0:
        raise ValueError("Левая граница a0 должна быть строго меньше правой b0.")
    if n_steps < 1:
        raise ValueError("Число шагов n_steps должно быть не меньше 1.")

    fa = func(a0)
    fb = func(b0)
    if fa * fb >= 0:
        raise ValueError("На концах отрезка [a0; b0] функция должна иметь разные знаки.")

    a = float(a0)
    b = float(b0)
    steps: List[Dict[str, float | int | str]] = []

    for step in range(1, n_steps + 1):
        fa = func(a)
        fb = func(b)
        m = 0.5 * (a + b)
        fm = func(m)

        if fm == 0.0:
            next_side = "exact"
            a_next, b_next = m, m
        elif fa * fm < 0.0:
            next_side = "left"
            a_next, b_next = a, m
        else:
            next_side = "right"
            a_next, b_next = m, b

        steps.append(
            {
                "n": step,
                "a_prev": a,
                "b_prev": b,
                "m": m,
                "f_a_prev": fa,
                "f_m": fm,
                "f_b_prev": fb,
                "a": a_next,
                "b": b_next,
                "f_a": func(a_next),
                "f_b": func(b_next),
                "length": b_next - a_next,
                "next_side": next_side,
            }
        )
        a, b = a_next, b_next

    return steps


def steps_for_tolerance(a0: float, b0: float, tol: float) -> Dict[str, int | float]:
    """Считает минимальное число шагов для достижения точности tol.

    Возвращает:
      - steps_interval: минимальное n, при котором длина отрезка b_n - a_n <= tol;
      - steps_midpoint: минимальное n, при котором ошибка середины (b_n - a_n)/2 <= tol.
    """
    if a0 >= b0 or tol <= 0:
        raise ValueError("Требуются a0 < b0 и tol > 0.")

    initial_len = b0 - a0
    steps_interval = math.ceil(math.log2(initial_len / tol))
    steps_midpoint = max(0, math.ceil(math.log2(initial_len / (2.0 * tol))))

    return {
        "initial_length": initial_len,
        "tolerance": tol,
        "steps_interval": int(steps_interval),
        "length_at_steps_interval": initial_len / (2 ** steps_interval),
        "steps_midpoint": int(steps_midpoint),
        "midpoint_error_at_steps_midpoint": initial_len / (2 ** (steps_midpoint + 1)),
    }


def git_bisect_metrics(n_commits: int, minutes_per_check: float = 15.0) -> Dict[str, float | int]:
    """Оценивает число проверок и время поиска виновного коммита для N коммитов."""
    if n_commits < 1:
        raise ValueError("Число коммитов должно быть положительным.")

    bisect_worst = math.ceil(math.log2(n_commits))
    bisect_minutes = bisect_worst * minutes_per_check
    linear_worst = n_commits
    linear_avg = (n_commits + 1) / 2.0
    linear_worst_minutes = linear_worst * minutes_per_check
    linear_avg_minutes = linear_avg * minutes_per_check

    return {
        "n_commits": n_commits,
        "minutes_per_check": minutes_per_check,
        "bisect_worst_checks": int(bisect_worst),
        "bisect_worst_minutes": bisect_minutes,
        "bisect_worst_hours": bisect_minutes / 60.0,
        "linear_worst_checks": linear_worst,
        "linear_worst_minutes": linear_worst_minutes,
        "linear_worst_hours": linear_worst_minutes / 60.0,
        "linear_worst_days": linear_worst_minutes / (60.0 * 24.0),
        "linear_avg_checks": linear_avg,
        "linear_avg_minutes": linear_avg_minutes,
        "linear_avg_hours": linear_avg_minutes / 60.0,
        "linear_avg_days": linear_avg_minutes / (60.0 * 24.0),
        "speedup_worst": linear_worst / bisect_worst,
        "speedup_avg": linear_avg / bisect_worst,
    }


def simulate_flaky_bisect(
    n_commits: int,
    false_fail_prob: float,
    n_trials: int = 2000,
    seed: int = 42,
    repeats: int = 1,
) -> Dict[str, float | int]:
    """Моделирует поиск первого сломанного коммита при нестабильном (flaky) тесте.

    В каждом испытании случайно выбирается истинный первый плохой коммит
    (индекс от 1 до n_commits - 1; коммит 0 гарантированно рабочий).
    Если коммит >= bad_idx, тест падает всегда.
    Если коммит < bad_idx, тест случайно падает с вероятностью false_fail_prob.
    При repeats > 1 коммит считается плохим по большинству падений из repeats запусков.
    """
    if n_commits < 3:
        raise ValueError("Для симуляции нужно минимум 3 коммита.")
    if not (0.0 <= false_fail_prob <= 1.0):
        raise ValueError("Вероятность ложного падения должна быть в [0, 1].")
    if repeats < 1 or repeats % 2 == 0:
        raise ValueError("repeats должен быть положительным нечётным числом.")

    rng = random.Random(seed)
    exact_hits = 0
    total_abs_shift = 0
    total_checks = 0

    for _ in range(n_trials):
        bad_idx = rng.randint(1, n_commits - 1)
        lo = 1
        hi = n_commits - 1
        checks = 0

        while lo < hi:
            mid = (lo + hi) // 2
            checks += repeats
            if mid >= bad_idx:
                is_bad = True
            else:
                fails = sum(1 for _ in range(repeats) if rng.random() < false_fail_prob)
                is_bad = fails > repeats // 2

            if is_bad:
                hi = mid
            else:
                lo = mid + 1

        if lo == bad_idx:
            exact_hits += 1
        total_abs_shift += abs(lo - bad_idx)
        total_checks += checks

    error_rate = 1.0 - (exact_hits / n_trials)
    return {
        "n_commits": n_commits,
        "false_fail_prob": false_fail_prob,
        "repeats": repeats,
        "n_trials": n_trials,
        "exact_hit_rate": exact_hits / n_trials,
        "error_rate": error_rate,
        "mean_abs_shift": total_abs_shift / n_trials,
        "avg_test_runs": total_checks / n_trials,
    }
