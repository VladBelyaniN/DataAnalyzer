
import numpy as np
from typing import Dict, List, Tuple
import json
from dataclasses import dataclass
from statistics import mean, median, stdev, variance
from functools import lru_cache
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Результат статистического анализа данных."""
    mean: float
    median: float
    std: float
    variance: float
    min_value: float
    max_value: float
    outliers: List[float]
    processing_time: float


class OptimizedDataAnalyzer:
    """Оптимизированный анализатор числовых данных."""

    def __init__(self, data_size: int = 100000):
        self.data = np.random.uniform(0, 1000, data_size)
        self.results = None

    @lru_cache(maxsize=1)
    def calculate_statistics(self, use_numpy: bool = True) -> AnalysisResult:
        """Вычисляет основные статистические показатели."""
        start_time = time.time()

        if use_numpy:
            result = self._calculate_with_numpy()
        else:
            result = self._calculate_without_numpy()

        processing_time = time.time() - start_time

        self.results = AnalysisResult(
            mean=result["mean"],
            median=result["median"],
            std=result["std"],
            variance=result["variance"],
            min_value=result["min"],
            max_value=result["max"],
            outliers=result["outliers"],
            processing_time=processing_time
        )

        return self.results

    def _calculate_with_numpy(self) -> Dict:
        """Вычисление с использованием NumPy."""
        data = self.data

        mean_val = np.mean(data)
        median_val = np.median(data)
        std_val = np.std(data, ddof=1)
        var_val = np.var(data, ddof=1)

        # Выбросы (правило 3 сигм)
        outliers = data[np.abs(data - mean_val) > 2 * std_val]

        return {
            "mean": float(mean_val),
            "median": float(median_val),
            "std": float(std_val),
            "variance": float(var_val),
            "min": float(np.min(data)),
            "max": float(np.max(data)),
            "outliers": outliers.tolist()
        }

    def _calculate_without_numpy(self) -> Dict:
        """Вычисление с использованием стандартной библиотеки Python."""
        data = self.data.tolist()

        mean_val = mean(data)
        median_val = median(data)
        std_val = stdev(data)
        var_val = variance(data)

        # Выбросы
        outliers = [
            x for x in data
            if abs(x - mean_val) > 2 * std_val
        ]

        return {
            "mean": mean_val,
            "median": median_val,
            "std": std_val,
            "variance": var_val,
            "min": min(data),
            "max": max(data),
            "outliers": outliers
        }

    def find_correlations(self, sample_size: int = 1000) -> List[Tuple]:
        """Поиск корреляций между случайными выборками."""
        correlations = []

        if len(self.data) < 20:
            return correlations

        for i in range(min(sample_size, 1000)):
            x = np.random.choice(self.data, 20)
            y = np.random.choice(self.data, 20)

            if len(x) == 20 and len(y) == 20:
                correlation = self._calculate_correlation(x, y)
                if abs(correlation) > 0.7:
                    correlations.append((i, correlation))

        return sorted(
            correlations,
            key=lambda item: abs(item[1]),
            reverse=True
        )[:10]

    def _calculate_correlation(self, x, y) -> float:
        """Вычисление коэффициента корреляции."""
        if len(x) != len(y):
            return 0.0

        if hasattr(np, "corrcoef"):
            return float(np.corrcoef(x, y)[0, 1])

        # Альтернативное вычисление
        n = len(x)
        mean_x = sum(x) / n
        mean_y = sum(y) / n

        numerator = sum(
            (x[i] - mean_x) * (y[i] - mean_y)
            for i in range(n)
        )

        denominator = (
            sum((xi - mean_x) ** 2 for xi in x) *
            sum((yi - mean_y) ** 2 for yi in y)
        ) ** 0.5

        return numerator / denominator if denominator else 0.0

    def save_results(self, filename: str = "analysis_results.json"):
        """Сохранение результатов анализа в JSON."""
        if self.results is None:
            self.calculate_statistics()

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(
                self.results.__dict__,
                file,
                indent=4,
                ensure_ascii=False
            )

        logger.info("Результаты сохранены в %s", filename)


# main_optimized.py

def main():
    """Демонстрация работы анализатора."""
    print("Оптимизированный анализатор данных")

    configurations = [
        {"size": 10000, "use_numpy": True},
        {"size": 100000, "use_numpy": True},
        {"size": 1000000, "use_numpy": True},
        {"size": 100000, "use_numpy": False}
    ]

    for config in configurations:
        print(f"\nАнализ данных размером {config['size']}")

        analyzer = OptimizedDataAnalyzer(config["size"])
        result = analyzer.calculate_statistics(config["use_numpy"])

        print(f"Среднее: {result.mean:.2f}")
        print(f"Медиана: {result.median:.2f}")
        print(f"Стандартное отклонение: {result.std:.2f}")
        print(f"Время обработки: {result.processing_time:.4f} сек.")

        analyzer.save_results(
            f"results_{config['size']}.json"
        )


if __name__ == "__main__":
    main()
