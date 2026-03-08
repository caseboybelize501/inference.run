class Model:
    def __init__(self, name, parameters):
        self.name = name
        self.parameters = parameters

    def get_info(self):
        return {
            "name": self.name,
            "parameters": self.parameters
        }
