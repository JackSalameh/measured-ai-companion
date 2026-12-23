"""Lab answer, chapter 17 (Volume III): P1 with chapter 9's cascade in front of the model. A share g of requests,
triangular(0.3, 0.5, 0.7), is answered by the cheap gate and never reaches the model; everything else as WB3.17-a."""
import random

import tco17 as t

xs = t.sample(20000)
rng = random.Random(1702)
api0, api1, diff1 = [], [], []
for x in xs:
    g = rng.triangular(0.3, 0.7, 0.5)
    y = dict(x, calls=x["calls"] * (1 - g))
    api0.append(t.api_cost(x))
    api1.append(t.api_cost(y))
    diff1.append(t.self_cost(y) - t.api_cost(y))
print(f"API option without the cascade: median {t.quantile(api0, 0.5):,.0f}")
print(f"API option with the cascade:    median {t.quantile(api1, 0.5):,.0f}")
print(f"saving from the cascade: median {t.quantile([a - b for a, b in zip(api0, api1)], 0.5):,.0f} a month")
print(f"self-hosting cheaper with the cascade in {sum(d < 0 for d in diff1) / len(xs):.3f} of draws")
