from scoutiq.pipelines.preparation import prepare
from scoutiq.settings import configure_logging

if __name__ == "__main__":
    configure_logging()
    prepare()
