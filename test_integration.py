import json
import numpy as np

from optimized_data_analyzer import OptimizedDataAnalyzer


def test_complete_workflow(tmp_path):
    analyzer = OptimizedDataAnalyzer(data_size=100)

    # Вычисление статистики
    statistics = analyzer.calculate_statistics()

    assert statistics.mean > 0

    # Поиск корреляций
    correlations = analyzer.find_correlations(
        sample_size=10
    )

    assert isinstance(correlations, list)

    # Сохранение результатов
    file_path = tmp_path / "results.json"

    analyzer.save_results(str(file_path))

    assert file_path.exists()

    # Чтение сохранённого файла
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    assert "metadata" in data
    assert "statistics" in data
    assert "top_correlations" in data


def test_numpy_and_without_numpy():
    first = OptimizedDataAnalyzer(data_size=100)
    result_numpy = first.calculate_statistics(use_numpy=True)

    second = OptimizedDataAnalyzer(data_size=100)
    result_python = second.calculate_statistics(use_numpy=False)

    assert result_numpy.mean >= 0
    assert result_python.mean >= 0

    assert result_numpy.min_value >= 0
    assert result_python.min_value >= 0