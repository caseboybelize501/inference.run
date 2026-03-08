class QuantOutcomeLib:
    def __init__(self):
        self.library = {}

    def add_outcome(self, model_family, outcome):
        if model_family not in self.library:
            self.library[model_family] = []
        self.library[model_family].append(outcome)

    def get_outcomes(self, model_family):
        return self.library.get(model_family, [])
