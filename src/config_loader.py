import yaml


class Config:
    def __init__(self, adict):
        self.__dict__.update(
            {k: Config(v) if isinstance(v, dict) else v for k, v in adict.items()}
        )


with open("config.yaml", "r") as f:
    cfg = Config(yaml.safe_load(f))
