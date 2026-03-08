class ConfigPerfStore:
    def __init__(self):
        self.store = {}

    def add_config(self, config, performance):
        self.store[config] = performance

    def get_config(self, config):
        return self.store.get(config, None)
