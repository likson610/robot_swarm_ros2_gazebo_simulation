class String:
    def __init__(self, data=""):
        self.data = data

    def __repr__(self):
        return f"String(data={self.data!r})"
