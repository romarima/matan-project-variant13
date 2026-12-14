"""Основной скрипт экспериментов и генерации графиков (Вариант 13)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bisection_core import (
    bisection_steps,
    df,
    f,
    git_bisect_metrics,
    simulate_flaky_bisect,
    steps_for_tolerance,
)

ROOT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = ROOT_DIR / "figures"
SLIDES_FIGURES_DIR = FIGURES_DIR / "slides"
SUMMARY_PATH = ROOT_DIR / "results_summary.json"


def verify_math_and_bisection() -> Dict[str, Any]:
    """Проверяет математические свойства, первые 5 шагов и точность 10^-6."""
    assert f(1.0) == -1.0 and f(1.0) < 0.0
    assert f(2.0) == 5.0 and f(2.0) > 0.0

    # Проверка монотонности f'(x) = 3x^2 - 1 > 0 на [1; 2]
    grid = np.linspace(1.0, 2.0, 1000)
    assert np.all(np.array([df(float(x)) for x in grid]) > 0.0)

    # 50 шагов для высокоточного корня
    steps_50 = bisection_steps(f, 1.0, 2.0, 50)
    x_star = 0.5 * (steps_50[-1]["a"] + steps_50[-1]["b"])
    assert abs(f(x_star)) < 1e-14
    assert abs(steps_50[-1]["b"] - steps_50[-1]["a"]) < 1e-14

    # Проверка монотонности границ, вложенности, ограниченности и длины 2^-n
    prev_a = 1.0
    prev_b = 2.0
    for s in steps_50:
        n = int(s["n"])
        a = float(s["a"])
        b = float(s["b"])
        assert a >= prev_a, f"a_{n} убывает!"
        assert b <= prev_b, f"b_{n} возрастает!"
        assert 1.0 <= a < b <= 2.0, f"Выход за границы [1; 2] на шаге {n}"
        expected_len = 1.0 / (2 ** n)
        assert abs(float(s["length"]) - expected_len) < 1e-16
        assert a <= x_star <= b
        prev_a, prev_b = a, b

    # Проверка первых 5 шагов с точными ручными вычислениями
    steps_5 = steps_50[:5]
    expected_intervals = [
        (1.0, 1.5),
        (1.25, 1.5),
        (1.25, 1.375),
        (1.3125, 1.375),
        (1.3125, 1.34375),
    ]
    for idx, (exp_a, exp_b) in enumerate(expected_intervals):
        assert steps_5[idx]["a"] == exp_a
        assert steps_5[idx]["b"] == exp_b

    # Точность 10^-6
    tol_info = steps_for_tolerance(1.0, 2.0, 1e-6)
    assert tol_info["steps_interval"] == 20
    assert (1.0 / (2 ** 19)) > 1e-6
    assert (1.0 / (2 ** 20)) < 1e-6
    assert tol_info["steps_midpoint"] == 19
    assert abs(float(steps_50[19]["b"]) - float(steps_50[19]["a"]) - 2 ** (-20)) < 1e-18
    # Середина отрезка [a_19; b_19] (это m_20 = steps_50[19]["m"]) имеет ошибку <= (b_19 - a_19)/2 = 2^-20 < 10^-6
    mid_of_19 = 0.5 * (float(steps_50[18]["a"]) + float(steps_50[18]["b"]))
    assert abs(mid_of_19 - x_star) < 1e-6

    return {
        "f_1": f(1.0),
        "f_2": f(2.0),
        "x_star": x_star,
        "f_x_star": f(x_star),
        "steps_5": steps_5,
        "steps_20": steps_50[:20],
        "tolerance_1e_6": tol_info,
    }


def run_git_bisect_experiment(n_commits: int = 100, broken_commit_num: int = 63) -> Dict[str, Any]:
    """Создаёт временный git-репозиторий из n_commits коммитов и находит поломку через git bisect run."""
    assert 2 <= broken_commit_num <= n_commits

    with tempfile.TemporaryDirectory(prefix="bisect_exp_") as tmpdir:
        repo = Path(tmpdir)

        def git(args: List[str], check: bool = True) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", *args],
                cwd=repo,
                text=True,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                check=check,
            )

        git(["init"])
        git(["config", "user.name", "Student Tester"])
        git(["config", "user.email", "student@example.edu"])

        test_code = (
            "import sys\n"
            "from calc import compute\n"
            "if compute(5) != 25:\n"
            "    sys.exit(1)\n"
            "sys.exit(0)\n"
        )
        (repo / "test_calc.py").write_text(test_code, encoding="utf-8")

        commit_hashes: Dict[int, str] = {}
        for i in range(1, n_commits + 1):
            if i < broken_commit_num:
                calc_code = f"def compute(x: int) -> int:\n    # commit {i:03d}\n    return x * x\n"
                msg = f"Commit {i:03d}: valid build"
            elif i == broken_commit_num:
                calc_code = f"def compute(x: int) -> int:\n    # commit {i:03d} introduced bug\n    return x * x + 1\n"
                msg = f"Commit {i:03d}: refactor compute (bug)"
            else:
                calc_code = f"def compute(x: int) -> int:\n    # commit {i:03d}\n    return x * x + 1\n"
                msg = f"Commit {i:03d}: follow-up change"

            (repo / "calc.py").write_text(calc_code, encoding="utf-8")
            git(["add", "calc.py", "test_calc.py"])
            git(["commit", "-m", msg, "--quiet"])
            rev = git(["rev-parse", "HEAD"]).stdout.strip()
            commit_hashes[i] = rev

        # Проверка, что первый коммит проходит тест, а последний падает
        git(["checkout", commit_hashes[1], "--quiet"])
        r_good = subprocess.run([sys.executable, "test_calc.py"], cwd=repo)
        assert r_good.returncode == 0

        git(["checkout", commit_hashes[n_commits], "--quiet"])
        r_bad = subprocess.run([sys.executable, "test_calc.py"], cwd=repo)
        assert r_bad.returncode == 1

        # Запуск git bisect start HEAD <good> и git bisect run
        git(["bisect", "start", commit_hashes[n_commits], commit_hashes[1]])
        bisect_res = git(["bisect", "run", sys.executable, "test_calc.py"])
        bisect_log = git(["bisect", "log"]).stdout
        git(["bisect", "reset"])

        output = bisect_res.stdout + "\n" + bisect_res.stderr
        match = re.search(r"([0-9a-f]{40}) is the first '?bad'? commit", output)
        assert match is not None, f"Не удалось распарсить результат git bisect:\n{output}"
        found_hash = match.group(1)

        expected_hash = commit_hashes[broken_commit_num]
        assert found_hash == expected_hash, f"Ожидался {expected_hash}, найден {found_hash}"

        # Считаем реальные шаги проверки из git bisect log
        checked_steps: List[Dict[str, str]] = []
        for line in bisect_log.splitlines():
            m_step = re.match(r"^git bisect (good|bad) ([0-9a-f]{40})(?:\s+#\s*(.*))?$", line.strip())
            if m_step:
                verdict, h, comment = m_step.groups()
                # Пропускаем первые две стартовые команды (bad HEAD и good Commit 001)
                if h in (commit_hashes[n_commits], commit_hashes[1]) and len(checked_steps) < 2 and verdict in ("bad", "good"):
                    continue
                checked_steps.append(
                    {
                        "verdict": verdict,
                        "hash_short": h[:7],
                        "comment": (comment or "").strip(),
                    }
                )

        # Альтернативно считаем строки "# good:" / "# bad:" из лога (исключая initial)
        step_lines = [
            ln.strip()
            for ln in bisect_log.splitlines()
            if ln.strip().startswith("git bisect ")
            and not ln.strip().startswith("git bisect start")
        ]
        # Первые 2 строки в git bisect log — это исходные границы bad и good
        actual_checks = max(0, len(step_lines) - 2)
        max_allowed = math.ceil(math.log2(n_commits))
        assert 1 <= actual_checks <= max_allowed, f"Слишком много проверок: {actual_checks} > {max_allowed}"

        return {
            "n_commits": n_commits,
            "broken_commit_num": broken_commit_num,
            "expected_hash_short": expected_hash[:7],
            "found_hash_short": found_hash[:7],
            "found_commit_message": f"Commit {broken_commit_num:03d}: refactor compute (bug)",
            "actual_checks": actual_checks,
            "theoretical_max_checks": max_allowed,
            "bisect_steps_log": step_lines,
        }


def run_scaling_and_flaky_analysis() -> Dict[str, Any]:
    """Считает метрики git bisect для разных N и моделирует нестабильные тесты."""
    scales = [100, 1000, 10000, 100000, 1000000]
    scaling_table = [git_bisect_metrics(n, minutes_per_check=15.0) for n in scales]

    m1000 = scaling_table[1]
    assert m1000["n_commits"] == 1000
    assert m1000["bisect_worst_checks"] == 10
    assert m1000["bisect_worst_minutes"] == 150.0
    assert abs(m1000["bisect_worst_hours"] - 2.5) < 1e-12
    assert m1000["linear_worst_checks"] == 1000
    assert abs(m1000["linear_worst_hours"] - 250.0) < 1e-12
    assert abs(m1000["speedup_worst"] - 100.0) < 1e-12

    probs = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30]
    flaky_1 = [simulate_flaky_bisect(1000, p, n_trials=2000, seed=42, repeats=1) for p in probs]
    flaky_3 = [simulate_flaky_bisect(1000, p, n_trials=2000, seed=42, repeats=3) for p in probs]

    assert flaky_1[0]["error_rate"] == 0.0
    assert flaky_3[0]["error_rate"] == 0.0
    assert flaky_1[2]["error_rate"] > flaky_3[2]["error_rate"]

    return {
        "scaling_table": scaling_table,
        "flaky_single_run": flaky_1,
        "flaky_triple_vote": flaky_3,
    }


def _style_axes(ax: plt.Axes, theme: str) -> None:
    if theme == "report":
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, linestyle="--", linewidth=0.6, color="#CCCCCC", alpha=0.85)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#222222")
            ax.spines[spine].set_linewidth(0.8)
        ax.tick_params(colors="#111111", labelsize=9.5)
    else:
        ax.set_facecolor("#FAF9F6")
        ax.grid(True, linestyle="-", linewidth=0.6, color="#DCDAD3", alpha=0.9)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#111111")
            ax.spines[spine].set_linewidth(0.9)
        ax.tick_params(colors="#111111", labelsize=10)


def generate_figures(summary: Dict[str, Any]) -> None:
    """Генерирует 4 графика для отчёта (белый фон) и 4 для слайдов (швейцарская палитра)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SLIDES_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    x_star = summary["math"]["x_star"]
    steps_5 = summary["math"]["steps_5"]
    steps_20 = summary["math"]["steps_20"]
    scaling_table = summary["scaling"]["scaling_table"]
    flaky_1 = summary["scaling"]["flaky_single_run"]
    flaky_3 = summary["scaling"]["flaky_triple_vote"]

    for theme in ("report", "slide"):
        is_slide = theme == "slide"
        fig_bg = "#F6F5F0" if is_slide else "#FFFFFF"
        c_primary = "#FF4500" if is_slide else "#B22222"
        c_dark = "#111111" if is_slide else "#1B365D"
        c_mid = "#4A4A46" if is_slide else "#2E6B4E"
        c_muted = "#7A7A72" if is_slide else "#555555"

        # --- График 1: f(x) = x^3 - x - 1 и первые 5 отрезков ---
        fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=320)
        fig.patch.set_facecolor(fig_bg)
        _style_axes(ax, theme)

        xs = np.linspace(0.9, 2.08, 400)
        ys = xs ** 3 - xs - 1.0
        ax.axhline(0.0, color=c_dark, linewidth=1.0, linestyle="-", alpha=0.65)
        ax.plot(xs, ys, color=c_dark, linewidth=2.2, label=r"$f(x) = x^3 - x - 1$")
        ax.scatter([x_star], [0.0], color=c_primary, s=55, zorder=6, label=f"Корень $x^* \\approx {x_star:.6f}$")

        # Вложенные отрезки [a_0; b_0] .. [a_5; b_5] в нижней части графика
        intervals = [(1.0, 2.0)] + [(float(s["a"]), float(s["b"])) for s in steps_5]
        y_levels = np.linspace(-1.6, -4.1, len(intervals))
        for idx, (a_i, b_i) in enumerate(intervals):
            yv = y_levels[idx]
            col = c_primary if idx == 5 else (c_dark if idx == 0 else c_mid)
            lw = 3.0 if idx in (0, 5) else 2.2
            ax.plot([a_i, b_i], [yv, yv], color=col, linewidth=lw, marker="|", markersize=8)
            label_txt = f"n={idx}: [{a_i:.5g}; {b_i:.5g}]"
            ax.text(b_i + 0.025, yv, label_txt, va="center", ha="left", fontsize=8.5, color="#111111")

        ax.axvline(x_star, color=c_primary, linewidth=1.0, linestyle=":", alpha=0.8)
        ax.set_xlim(0.88, 2.38)
        ax.set_ylim(-4.6, 5.5)
        ax.set_xlabel("x", fontsize=10.5, color="#111111")
        ax.set_ylabel("f(x)", fontsize=10.5, color="#111111")
        ax.set_title("Функция f(x) = x³ - x - 1 и первые 5 шагов деления пополам", fontsize=11.5, color="#111111", pad=10)
        ax.legend(loc="upper left", frameon=True, facecolor=fig_bg, edgecolor="#DCDAD3" if is_slide else "#CCCCCC", fontsize=9)
        fig.tight_layout()
        out1 = (SLIDES_FIGURES_DIR / "slide_fig1_function_steps.png") if is_slide else (FIGURES_DIR / "fig1_function_steps.png")
        fig.savefig(out1, dpi=320, facecolor=fig_bg)
        plt.close(fig)

        # --- График 2: a_n, b_n и длина b_n - a_n (log-шкала) ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.3), dpi=320)
        fig.patch.set_facecolor(fig_bg)
        _style_axes(ax1, theme)
        _style_axes(ax2, theme)

        ns = [0] + [int(s["n"]) for s in steps_20]
        as_ = [1.0] + [float(s["a"]) for s in steps_20]
        bs_ = [2.0] + [float(s["b"]) for s in steps_20]
        lens = [1.0] + [float(s["length"]) for s in steps_20]

        ax1.step(ns, as_, where="post", color=c_dark, linewidth=2.0, marker="o", markersize=3.5, label=r"$a_n$ (снизу)")
        ax1.step(ns, bs_, where="post", color=c_primary, linewidth=2.0, marker="s", markersize=3.5, label=r"$b_n$ (сверху)")
        ax1.axhline(x_star, color=c_mid, linewidth=1.2, linestyle="--", label=f"$x^* \\approx {x_star:.4f}$")
        ax1.set_xlabel("Номер шага n", fontsize=10, color="#111111")
        ax1.set_ylabel("Значение границы", fontsize=10, color="#111111")
        ax1.set_title("Сходимость границ $a_n$ и $b_n$", fontsize=11, color="#111111")
        ax1.set_xticks(range(0, 21, 4))
        ax1.legend(loc="upper right", frameon=True, facecolor=fig_bg, edgecolor="#DCDAD3" if is_slide else "#CCCCCC", fontsize=8.8)

        ax2.semilogy(ns, lens, color=c_primary, linewidth=2.2, marker="o", markersize=4, label=r"$b_n - a_n = 2^{-n}$")
        ax2.axhline(1e-6, color=c_dark, linewidth=1.2, linestyle="--", label=r"Точность $\varepsilon = 10^{-6}$")
        ax2.scatter([20], [lens[20]], color=c_dark, s=55, zorder=6)
        ax2.annotate(
            f"n = 20\n({lens[20]:.2e})",
            xy=(20, lens[20]),
            xytext=(12.2, 2.2e-6),
            arrowprops={"arrowstyle": "->", "color": c_dark, "lw": 1.0},
            fontsize=8.8,
            color="#111111",
        )
        ax2.set_xlabel("Номер шага n", fontsize=10, color="#111111")
        ax2.set_ylabel("Длина отрезка (лог. шкала)", fontsize=10, color="#111111")
        ax2.set_title("Убывание длины отрезка $b_n - a_n$", fontsize=11, color="#111111")
        ax2.set_xticks(range(0, 21, 4))
        ax2.legend(loc="upper right", frameon=True, facecolor=fig_bg, edgecolor="#DCDAD3" if is_slide else "#CCCCCC", fontsize=8.8)

        fig.tight_layout()
        out2 = (SLIDES_FIGURES_DIR / "slide_fig2_convergence_log.png") if is_slide else (FIGURES_DIR / "fig2_convergence_log.png")
        fig.savefig(out2, dpi=320, facecolor=fig_bg)
        plt.close(fig)

        # --- График 3: git bisect vs линейный перебор (масштабирование N) ---
        fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=320)
        fig.patch.set_facecolor(fig_bg)
        _style_axes(ax, theme)

        n_vals = np.array([row["n_commits"] for row in scaling_table], dtype=float)
        bisect_vals = np.array([row["bisect_worst_checks"] for row in scaling_table], dtype=float)
        linear_vals = np.array([row["linear_worst_checks"] for row in scaling_table], dtype=float)

        ax.loglog(n_vals, linear_vals, color=c_muted, linewidth=2.0, linestyle="--", marker="s", markersize=5.5, label="Линейный перебор: N проверок")
        ax.loglog(n_vals, bisect_vals, color=c_primary, linewidth=2.4, marker="o", markersize=6.5, label=r"git bisect: $\lceil \log_2 N \rceil$ проверок")

        for n_pt, b_pt, l_pt in zip(n_vals, bisect_vals, linear_vals):
            ax.text(n_pt, b_pt * 1.38, f"{int(b_pt)}", ha="center", va="bottom", fontsize=8.8, color=c_primary, fontweight="bold")
            if n_pt in (100, 1000, 100000):
                ax.text(n_pt, l_pt * 0.62, f"{int(l_pt):,}".replace(",", " "), ha="center", va="top", fontsize=8.2, color=c_muted)

        ax.set_xlabel("Число коммитов N (лог. шкала)", fontsize=10, color="#111111")
        ax.set_ylabel("Число проверок (лог. шкала)", fontsize=10, color="#111111")
        ax.set_title("Масштабирование: git bisect против линейного перебора", fontsize=11.2, color="#111111", pad=10)
        ax.set_ylim(3, 3e6)
        ax.legend(loc="upper left", frameon=True, facecolor=fig_bg, edgecolor="#DCDAD3" if is_slide else "#CCCCCC", fontsize=9)
        fig.tight_layout()
        out3 = (SLIDES_FIGURES_DIR / "slide_fig3_git_bisect_scaling.png") if is_slide else (FIGURES_DIR / "fig3_git_bisect_scaling.png")
        fig.savefig(out3, dpi=320, facecolor=fig_bg)
        plt.close(fig)

        # --- График 4: Нестабильные (flaky) тесты в git bisect ---
        fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=320)
        fig.patch.set_facecolor(fig_bg)
        _style_axes(ax, theme)

        p_pct = [row["false_fail_prob"] * 100.0 for row in flaky_1]
        err_1 = [row["error_rate"] * 100.0 for row in flaky_1]
        err_3 = [row["error_rate"] * 100.0 for row in flaky_3]

        ax.plot(p_pct, err_1, color=c_primary, linewidth=2.3, marker="o", markersize=6, label="1 прогон теста на шаг")
        ax.plot(p_pct, err_3, color=c_dark, linewidth=2.1, linestyle="-.", marker="^", markersize=6, label="3 прогона (голосование большинством)")

        for x_p, y1, y3 in zip(p_pct, err_1, err_3):
            if x_p > 0:
                ax.text(x_p, y1 + 2.4, f"{y1:.1f}%", ha="center", va="bottom", fontsize=8.5, color=c_primary)
                if x_p <= 2.5:
                    ax.text(x_p + 0.8, y3 + 1.5, f"{y3:.1f}%", ha="left", va="bottom", fontsize=8.5, color=c_dark)
                else:
                    ax.text(x_p, y3 - 3.6, f"{y3:.1f}%", ha="center", va="top", fontsize=8.5, color=c_dark)

        ax.set_xlabel("Вероятность случайного падения теста, %", fontsize=10, color="#111111")
        ax.set_ylabel("Вероятность неверного результата bisect, %", fontsize=10, color="#111111")
        ax.set_title("Влияние нестабильных тестов на точность git bisect (N = 1000)", fontsize=11, color="#111111", pad=10)
        ax.set_ylim(-5, 92)
        ax.legend(loc="upper left", frameon=True, facecolor=fig_bg, edgecolor="#DCDAD3" if is_slide else "#CCCCCC", fontsize=9)
        fig.tight_layout()
        out4 = (SLIDES_FIGURES_DIR / "slide_fig4_flaky_bisect.png") if is_slide else (FIGURES_DIR / "fig4_flaky_bisect.png")
        fig.savefig(out4, dpi=320, facecolor=fig_bg)
        plt.close(fig)


def main() -> None:
    print("1/4 Проверка математической части и метода деления пополам...")
    math_res = verify_math_and_bisection()
    print(f"    Корень x* = {math_res['x_star']:.10f}, f(x*) = {math_res['f_x_star']:.2e}")
    print(f"    Точность 10^-6: n = {math_res['tolerance_1e_6']['steps_interval']} (по длине отрезка)")

    print("2/4 Запуск реального эксперимента git bisect run (100 коммитов)...")
    bisect_res = run_git_bisect_experiment(n_commits=100, broken_commit_num=63)
    print(
        f"    Найден коммит #{bisect_res['broken_commit_num']} ({bisect_res['found_hash_short']}) "
        f"за {bisect_res['actual_checks']} проверок (макс. по log2: {bisect_res['theoretical_max_checks']})"
    )

    print("3/4 Расчёт масштабирования и симуляция нестабильных тестов...")
    scaling_res = run_scaling_and_flaky_analysis()
    m1000 = scaling_res["scaling_table"][1]
    print(
        f"    N=1000: bisect={m1000['bisect_worst_checks']} проверок ({m1000['bisect_worst_hours']:.1f} ч) "
        f"vs линейно={m1000['linear_worst_checks']} ({m1000['linear_worst_hours']:.0f} ч)"
    )

    summary = {
        "math": math_res,
        "git_bisect_experiment": bisect_res,
        "scaling": scaling_res,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("4/4 Генерация графиков в figures/ и figures/slides/...")
    generate_figures(summary)
    print("Готово! Все assert-ы пройдены успешно.")


if __name__ == "__main__":
    main()
