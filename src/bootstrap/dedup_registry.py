class DedupRegistry:
    def __init__(self):
        self.registry = {}

    def register(self, model_hash, config_hash):
        if model_hash not in self.registry:
            self.registry[model_hash] = set()
        self.registry[model_hash].add(config_hash)

    def is_duplicate(self, model_hash, config_hash):
        return model_hash in self.registry and config_hash in self.registry[model_hash]
