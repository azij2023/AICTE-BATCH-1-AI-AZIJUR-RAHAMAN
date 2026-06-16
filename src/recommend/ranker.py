"""Re-rank candidate products by visual similarity and affordability."""
import config


def rank(candidates, price_max=None, alpha=None, beta=None, top_k=None):
    """Filter by price and score = alpha * similarity - beta * normalised_price."""
    alpha = config.RANK_ALPHA if alpha is None else alpha
    beta = config.RANK_BETA if beta is None else beta

    items = [c for c in candidates if price_max is None or c["price"] <= price_max]
    if not items:  # price filter too strict -> fall back to all candidates
        items = list(candidates)
    if not items:
        return []

    prices = [c["price"] for c in items]
    pmin, pmax = min(prices), max(prices)
    span = (pmax - pmin) or 1.0

    for c in items:
        norm_price = (c["price"] - pmin) / span
        c["score"] = alpha * c.get("similarity", 0.0) - beta * norm_price

    items.sort(key=lambda c: c["score"], reverse=True)
    return items[:top_k] if top_k else items
