from hezar.models import Model

models = {}
dynamic_dictionary = set()

async def load_models_on_startup():
    print("Loading CRAFT...")
    models["craft"] = Model.load("hezarai/CRAFT", device="cpu")
    print("CRAFT loaded")
