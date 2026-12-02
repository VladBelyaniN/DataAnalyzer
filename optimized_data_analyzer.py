
import json
import logging
import time
from dataclasses import asdict, dataclass
from statistics import mean, median, pstdev, pvariance
from typing import Dict, List, Tuple

import numpy as np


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
    data_count: int

    @property
    def std_dev(self):
        return self.std

    @property
    def min_val(self):
        return self.min_value

    @property
    def max_val(self):
        return self.max_value

    @property
    def range_val(self):
        return self.max_value - self.min_value

    @property
    def outlier_percentage(self):
        if self.data_count == 0:
            return 0.0
        return len(self.outliers) / self.data_count * 100

    def to_dict(self) -> Dict:
        result = asdict(self)
        result["std_dev"] = self.std
        result["min"] = self.min_value
        result["max"] = self.max_value
        result["outlier_percentage"] = self.outlier_percentage
        result["range_val"] = self.range_val
        return result


class OptimizedDataAnalyzer:
    """Оптимизированный анализатор числовых данных."""

    def __init__(self, data_size: int = 100000):
        if data_size <= 0:
            raise ValueError("Размер данных должен быть положительным")

        self.data_size = data_size
        self.data = np.random.uniform(0, 1000, data_size)
        self.results = None

    def calculate_statistics(self, use_numpy: bool = True) -> AnalysisResult:
        """Вычисляет основные статистические показатели."""

        if len(self.data) == 0:
            raise ValueError("Нельзя анализировать пустой набор данных")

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
            processing_time=processing_time,
            data_count=len(self.data)
        )

        return self.results

    def _calculate_with_numpy(self) -> Dict:
        """Вычисление с использованием NumPy."""

        data = self.data

        mean_val = np.mean(data)
        median_val = np.median(data)
        std_val = np.std(data, ddof=0)
        var_val = np.var(data, ddof=0)

        outliers = data[np.abs(data - mean_val) > 3 * std_val]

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
        """Вычисление со стандартной библиотекой Python."""

        data = self.data.tolist()

        mean_val = mean(data)
        median_val = median(data)
        std_val = pstdev(data)
        var_val = pvariance(data)

        outliers = [
            x for x in data
            if abs(x - mean_val) > 3 * std_val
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

        if sample_size < 0:
            raise ValueError(
                "Размер выборки не может быть отрицательным"
            )

        correlations = []

        if len(self.data) < 20:
            return correlations

        for i in range(min(sample_size, 1000)):
            x = np.random.choice(self.data, 20)
            y = np.random.choice(self.data, 20)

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

        if len(x) != len(y) or len(x) == 0:
            return 0.0

        if np.std(x) == 0 or np.std(y) == 0:
            return 0.0

        correlation = float(np.corrcoef(x, y)[0, 1])

        if not np.isfinite(correlation):
            return 0.0

        return correlation

   

    def save_results(self, filename: str = "analysis_results.json"):
        """Сохранение результатов анализа в JSON."""

        if self.results is None:
            self.calculate_statistics()

        correlations = self.find_correlations(sample_size=10)

        data = {
            "metadata": {
                "data_size": self.data_size,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")
            },
            "statistics": self.results.to_dict(),
            "top_correlations": [
                {
                    "index": int(index),
                    "correlation": float(correlation)
                }
                for index, correlation in correlations
            ]
        }

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

        logger.info("Результаты сохранены в %s", filename)
