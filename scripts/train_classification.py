from scoutiq.pipelines.training import train
from scoutiq.settings import configure_logging

if __name__ == "__main__":
    configure_logging()
    train("classification")
