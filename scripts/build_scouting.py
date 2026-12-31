from scoutiq.pipelines.scouting import build
from scoutiq.settings import configure_logging

if __name__ == "__main__":
    configure_logging()
    build()
