from optimized_data_analyzer import OptimizedDataAnalyzer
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