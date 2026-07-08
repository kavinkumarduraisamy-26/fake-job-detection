from utils.helper import save_training_outputs, train_and_evaluate


def main() -> None:
    artifact = train_and_evaluate()
    save_training_outputs(artifact)
    print(f"Best model: {artifact['model_name']}")
    print(f"Accuracy: {artifact['test_metrics']['accuracy']}")


if __name__ == "__main__":
    main()
