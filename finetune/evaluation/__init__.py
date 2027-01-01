"""统一评测的分组及运行顺序。"""

ADAPTERS = {
    "standard": "training_standard/standard/step-0250",
    "consistency": "training_consistency/consistency/step-0250",
}
ORDERS = {"base": ("original",), **{name: ("original", "shuffled") for name in ADAPTERS}}


JOBS = [(model, order) for model, orders in ORDERS.items() for order in orders]
