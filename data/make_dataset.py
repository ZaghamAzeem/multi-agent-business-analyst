"""Generate the synthetic NovaMart Retail transaction dataset.

    python data/make_dataset.py

The data is fictional but not random: it carries seasonality, a weekday rhythm,
regional differences, customer-type behaviour, promotion campaigns, a gradual
margin squeeze and two unusual weeks. Those patterns are what the analyst agents
are meant to discover, so they are generated deliberately rather than by noise.

The seed is fixed, so every run produces identical output.
"""

from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 20260902
OUTPUT_PATH = Path(__file__).resolve().parent / "business_data.csv"

START_DATE = date(2024, 9, 1)
END_DATE = date(2026, 8, 31)

COMPANY = "NovaMart Retail"

# --------------------------------------------------------------------- catalogue
# (name, category, base_price, cost_ratio, popularity)
# cost_ratio drives the margin story: groceries move volume at thin margins,
# beauty and office supplies are smaller but far more profitable.
PRODUCTS: list[tuple[str, str, float, float, float]] = [
    ('Aurora 55" 4K Smart TV', "Electronics", 549.00, 0.70, 1.5),
    ("Aurora Soundbar 300", "Electronics", 189.00, 0.66, 2.2),
    ("Pulse Wireless Earbuds", "Electronics", 79.00, 0.60, 4.8),
    ("Pulse Noise-Cancel Headphones", "Electronics", 159.00, 0.62, 2.6),
    ("Vertex 14 Laptop", "Electronics", 899.00, 0.73, 1.1),
    ("Vertex Tablet 11", "Electronics", 329.00, 0.71, 1.7),
    ("Nimbus Smartwatch S2", "Electronics", 199.00, 0.64, 2.4),
    ("Nimbus Fitness Band", "Electronics", 59.00, 0.58, 3.3),
    ("Halo Robot Vacuum", "Home & Kitchen", 279.00, 0.70, 1.9),
    ("Halo Air Purifier", "Home & Kitchen", 149.00, 0.66, 2.1),
    ("Cedar Cookware Set", "Home & Kitchen", 129.00, 0.62, 2.5),
    ("Cedar Chef Knife Block", "Home & Kitchen", 89.00, 0.58, 2.0),
    ("Brew Master Coffee Machine", "Home & Kitchen", 169.00, 0.64, 2.7),
    ("Brew Electric Kettle", "Home & Kitchen", 39.00, 0.57, 4.1),
    ("Loft Bedding Set", "Home & Kitchen", 79.00, 0.60, 2.8),
    ("Loft Memory Foam Pillow", "Home & Kitchen", 34.00, 0.55, 3.6),
    ("Harvest Organic Coffee 1kg", "Grocery", 22.00, 0.80, 11.5),
    ("Harvest Olive Oil 2L", "Grocery", 18.50, 0.83, 9.4),
    ("Harvest Breakfast Cereal Pack", "Grocery", 11.00, 0.85, 11.8),
    ("Harvest Pasta Selection", "Grocery", 9.50, 0.84, 10.2),
    ("Dairy Fresh Cheese Board", "Grocery", 16.00, 0.81, 8.5),
    ("Dairy Fresh Yogurt Pack", "Grocery", 7.50, 0.86, 9.9),
    ("Orchard Juice Crate", "Grocery", 14.00, 0.84, 8.2),
    ("Pantry Snack Variety Box", "Grocery", 19.00, 0.79, 8.6),
    ("Cove Cotton T-Shirt", "Apparel", 24.00, 0.52, 5.1),
    ("Cove Denim Jeans", "Apparel", 59.00, 0.56, 3.4),
    ("Cove Knit Sweater", "Apparel", 69.00, 0.58, 2.6),
    ("Trail Running Jacket", "Apparel", 89.00, 0.60, 2.2),
    ("Trail Hiking Boots", "Apparel", 119.00, 0.63, 1.8),
    ("Atlas Leather Belt", "Apparel", 34.00, 0.48, 2.4),
    ("Lumen Vitamin C Serum", "Beauty & Personal Care", 38.00, 0.44, 3.2),
    ("Lumen Daily Moisturiser", "Beauty & Personal Care", 29.00, 0.42, 3.8),
    ("Lumen Sunscreen SPF50", "Beauty & Personal Care", 21.00, 0.45, 3.5),
    ("Verve Hair Care Duo", "Beauty & Personal Care", 26.00, 0.46, 3.0),
    ("Verve Electric Shaver", "Beauty & Personal Care", 74.00, 0.61, 1.6),
    ("Botanica Gift Set", "Beauty & Personal Care", 49.00, 0.43, 2.0),
    ("Summit Yoga Mat", "Sports & Outdoors", 42.00, 0.55, 2.9),
    ("Summit Dumbbell Pair", "Sports & Outdoors", 64.00, 0.66, 2.1),
    ("Summit Resistance Band Set", "Sports & Outdoors", 27.00, 0.50, 3.1),
    ("Ridge Camping Tent 4P", "Sports & Outdoors", 189.00, 0.69, 1.2),
    ("Ridge Sleeping Bag", "Sports & Outdoors", 79.00, 0.64, 1.7),
    ("Velo City Bicycle", "Sports & Outdoors", 449.00, 0.74, 0.9),
    ("Clarity A4 Paper Case", "Office Supplies", 32.00, 0.72, 4.4),
    ("Clarity Ink Cartridge Pack", "Office Supplies", 54.00, 0.61, 3.7),
    ("Meridian Desk Lamp", "Office Supplies", 45.00, 0.54, 2.3),
    ("Meridian Ergonomic Chair", "Office Supplies", 249.00, 0.67, 1.3),
    ("Notary Notebook Bundle", "Office Supplies", 17.00, 0.47, 3.9),
    ("Notary Pen Set", "Office Supplies", 12.00, 0.44, 4.0),
]

CATEGORIES = sorted({product[1] for product in PRODUCTS})
PRODUCT_IDS = {product[0]: f"SKU-{index + 1:03d}" for index, product in enumerate(PRODUCTS)}

# Regions carry their own demand level and their own direction of travel.
# South is the underperformer; West is the strongest market.
REGIONS = {
    "West": {"weight": 1.35, "drift": 0.16, "margin_bias": 0.004},
    "North": {"weight": 1.05, "drift": 0.09, "margin_bias": 0.000},
    "Central": {"weight": 1.00, "drift": 0.06, "margin_bias": -0.002},
    "East": {"weight": 0.92, "drift": 0.11, "margin_bias": 0.002},
    "South": {"weight": 0.78, "drift": -0.20, "margin_bias": -0.008},
}

CUSTOMER_TYPES = {
    "Consumer": {"share": 0.70, "basket": 1.6, "qty": 1.0, "discount_bias": 0.00, "repeat": 0.55},
    "Business": {"share": 0.22, "basket": 2.4, "qty": 2.1, "discount_bias": 0.02, "repeat": 0.78},
    "Wholesale": {"share": 0.08, "basket": 3.1, "qty": 4.6, "discount_bias": 0.05, "repeat": 0.86},
}

CHANNELS_BY_TYPE = {
    "Consumer": [
        ("Online Store", 0.38),
        ("Mobile App", 0.27),
        ("Retail Store", 0.26),
        ("Marketplace", 0.09),
    ],
    "Business": [
        ("Online Store", 0.44),
        ("Retail Store", 0.34),
        ("Marketplace", 0.14),
        ("Mobile App", 0.08),
    ],
    "Wholesale": [("Online Store", 0.52), ("Retail Store", 0.40), ("Marketplace", 0.08)],
}

PAYMENT_BY_TYPE = {
    "Consumer": [
        ("Credit Card", 0.44),
        ("Digital Wallet", 0.31),
        ("Debit Card", 0.18),
        ("Cash", 0.07),
    ],
    "Business": [("Bank Transfer", 0.47), ("Credit Card", 0.33), ("Credit Account", 0.20)],
    "Wholesale": [("Bank Transfer", 0.61), ("Credit Account", 0.31), ("Credit Card", 0.08)],
}

# Monthly demand shape: a long holiday build-up, a January hangover, a summer dip.
MONTH_FACTOR = {
    1: 0.84,
    2: 0.88,
    3: 0.98,
    4: 1.00,
    5: 1.03,
    6: 0.97,
    7: 0.95,
    8: 0.99,
    9: 1.02,
    10: 1.08,
    11: 1.28,
    12: 1.34,
}

# Monday through Sunday.
WEEKDAY_FACTOR = [0.88, 0.93, 0.97, 1.02, 1.16, 1.24, 1.05]

# Category demand is not static: electronics fades through the second year while
# beauty accelerates. The value is the multiplier reached at the end of the period.
CATEGORY_DRIFT = {
    "Electronics": -0.30,
    "Home & Kitchen": 0.10,
    "Grocery": 0.18,
    "Apparel": 0.04,
    "Beauty & Personal Care": 0.46,
    "Sports & Outdoors": 0.12,
    "Office Supplies": 0.07,
}

# How aggressively each category is discounted, and how that grows over time.
# Electronics and apparel become progressively more promotional - that is the
# mechanism behind the margin squeeze the financial agent should find.
DISCOUNT_PROFILE = {
    "Electronics": {"rate": 0.50, "depth": 0.11, "growth": 0.65},
    "Apparel": {"rate": 0.48, "depth": 0.13, "growth": 0.55},
    "Home & Kitchen": {"rate": 0.32, "depth": 0.10, "growth": 0.18},
    "Grocery": {"rate": 0.24, "depth": 0.07, "growth": 0.10},
    "Beauty & Personal Care": {"rate": 0.21, "depth": 0.09, "growth": 0.05},
    "Sports & Outdoors": {"rate": 0.27, "depth": 0.11, "growth": 0.14},
    "Office Supplies": {"rate": 0.18, "depth": 0.08, "growth": 0.06},
}

# Named campaign weeks lift both volume and discount depth.
CAMPAIGNS = [
    (date(2024, 11, 25), date(2024, 12, 2), 1.75, 0.09, "Black Friday"),
    (date(2024, 12, 18), date(2024, 12, 24), 1.40, 0.05, "Festive Week"),
    (date(2025, 3, 14), date(2025, 3, 20), 1.28, 0.06, "Spring Sale"),
    (date(2025, 6, 20), date(2025, 6, 26), 1.22, 0.05, "Mid-Year Sale"),
    (date(2025, 11, 24), date(2025, 12, 1), 1.82, 0.11, "Black Friday"),
    (date(2025, 12, 17), date(2025, 12, 24), 1.45, 0.06, "Festive Week"),
    (date(2026, 3, 6), date(2026, 3, 9), 2.05, 0.14, "Flash Sale"),
    (date(2026, 6, 19), date(2026, 6, 25), 1.30, 0.07, "Mid-Year Sale"),
]

# Two unusual stretches the anomaly detector should surface.
DISRUPTIONS = [
    (date(2025, 11, 10), date(2025, 11, 16), 0.42),  # warehouse supply disruption
    (date(2026, 5, 4), date(2026, 5, 8), 0.55),  # payment provider outage
]

BASE_ORDERS_PER_DAY = 26.0
YEARLY_GROWTH = 0.155
PRICE_INFLATION = 0.035
# Cost inflation runs slightly ahead of price inflation, so margins thin out even
# before discounting is taken into account.
COST_INFLATION = 0.052
MISSING_PAYMENT_RATE = 0.004


def _weighted_choice(rng: random.Random, options: list[tuple[str, float]]) -> str:
    names = [name for name, _ in options]
    weights = [weight for _, weight in options]
    return rng.choices(names, weights=weights, k=1)[0]


def _progress(day: date) -> float:
    """Position in the dataset window: 0.0 on the first day, 1.0 on the last."""
    span = (END_DATE - START_DATE).days
    return (day - START_DATE).days / span


def _campaign_for(day: date) -> tuple[float, float, str]:
    for start, end, lift, extra_discount, name in CAMPAIGNS:
        if start <= day <= end:
            return lift, extra_discount, name
    return 1.0, 0.0, ""


def _disruption_for(day: date) -> float:
    for start, end, factor in DISRUPTIONS:
        if start <= day <= end:
            return factor
    return 1.0


def _daily_order_count(rng: random.Random, day: date) -> int:
    progress = _progress(day)
    trend = (1.0 + YEARLY_GROWTH) ** (progress * 2.0)
    campaign_lift, _, _ = _campaign_for(day)
    # A slow sinusoid stands in for the drift a real business shows month to month.
    wobble = 1.0 + 0.05 * math.sin(progress * 2.0 * math.pi * 3.0)
    expected = (
        BASE_ORDERS_PER_DAY
        * trend
        * MONTH_FACTOR[day.month]
        * WEEKDAY_FACTOR[day.weekday()]
        * campaign_lift
        * _disruption_for(day)
        * wobble
    )
    return max(1, int(rng.gauss(expected, expected * 0.16)))


def _build_customers(rng: random.Random) -> list[dict]:
    """Create the customer base once, with stable traits per customer."""
    customers: list[dict] = []
    region_names = list(REGIONS)
    region_weights = [REGIONS[name]["weight"] for name in region_names]
    type_names = list(CUSTOMER_TYPES)
    type_weights = [CUSTOMER_TYPES[name]["share"] for name in type_names]

    for index in range(1, 6501):
        customer_type = rng.choices(type_names, weights=type_weights, k=1)[0]
        customers.append(
            {
                "customer_id": f"CUST-{index:05d}",
                "customer_type": customer_type,
                "region": rng.choices(region_names, weights=region_weights, k=1)[0],
                # Spend appetite varies inside a type, which is what makes
                # value-based segmentation meaningful rather than a relabelling
                # of customer_type.
                "appetite": max(0.25, rng.lognormvariate(0.0, 0.52)),
                # Joining part-way through gives the customer agent genuine new
                # versus returning customers to work with.
                "joined_offset": int(abs(rng.gauss(0, 190))) if rng.random() < 0.55 else 0,
            }
        )
    return customers


def _category_weight(category: str, day: date) -> float:
    progress = _progress(day)
    drift = CATEGORY_DRIFT[category]
    # A declining category fades mostly in the back half rather than evenly.
    shaped = progress**1.6 if drift < 0 else progress
    return max(0.15, 1.0 + drift * shaped)


def _discount_for(rng: random.Random, category: str, customer_type: str, day: date) -> float:
    profile = DISCOUNT_PROFILE[category]
    progress = _progress(day)
    _, campaign_extra, _ = _campaign_for(day)

    rate = profile["rate"] * (1.0 + profile["growth"] * progress)
    if campaign_extra:
        rate = min(0.95, rate + 0.35)
    if rng.random() > rate:
        return 0.0

    depth = profile["depth"] * (1.0 + profile["growth"] * progress)
    depth += campaign_extra + CUSTOMER_TYPES[customer_type]["discount_bias"]
    value = rng.triangular(0.02, min(0.48, depth * 2.4), depth)
    return round(min(0.45, max(0.0, value)), 3)


def generate_rows() -> list[dict]:
    """Build the full order-line table, one dictionary per line item."""
    rng = random.Random(SEED)
    customers = _build_customers(rng)
    total_days = (END_DATE - START_DATE).days + 1

    products_by_category: dict[str, list[tuple]] = {name: [] for name in CATEGORIES}
    for product in PRODUCTS:
        products_by_category[product[1]].append(product)

    # Repeat purchasing: a pool of customers who have already bought, so the
    # returning-customer rate is a real property of the data rather than a label.
    active_pool: list[dict] = []
    rows: list[dict] = []
    order_sequence = 0

    for offset in range(total_days):
        day = START_DATE + timedelta(days=offset)
        progress = _progress(day)
        price_factor = 1.0 + PRICE_INFLATION * progress * 2.0
        cost_factor = 1.0 + COST_INFLATION * progress * 2.0
        _, _, campaign_name = _campaign_for(day)
        category_weights = [_category_weight(name, day) for name in CATEGORIES]

        eligible = [customer for customer in customers if customer["joined_offset"] <= offset]
        if not eligible:
            continue

        for _ in range(_daily_order_count(rng, day)):
            if active_pool and rng.random() < 0.52:
                customer = rng.choice(active_pool)
            else:
                customer = rng.choice(eligible)
                if rng.random() < CUSTOMER_TYPES[customer["customer_type"]]["repeat"]:
                    active_pool.append(customer)
                    if len(active_pool) > 4000:
                        active_pool.pop(0)

            profile = CUSTOMER_TYPES[customer["customer_type"]]
            region_meta = REGIONS[customer["region"]]
            # Regional drift decides whether the order happens at all, which is how
            # a strengthening or weakening market shows up as a change in order
            # count rather than in basket size. The 0.82 baseline leaves headroom
            # for growing regions to pull ahead as well as for South to fall behind.
            region_trend = 0.82 * (1.0 + region_meta["drift"] * progress * 2.0)
            if rng.random() > min(1.0, max(0.30, region_trend)):
                continue

            order_sequence += 1
            order_id = f"ORD-{order_sequence:06d}"
            channel = _weighted_choice(rng, CHANNELS_BY_TYPE[customer["customer_type"]])
            payment = _weighted_choice(rng, PAYMENT_BY_TYPE[customer["customer_type"]])
            # A small share of orders reach the warehouse before payment settles -
            # a realistic, minor data-quality wrinkle for the data analyst agent.
            if rng.random() < MISSING_PAYMENT_RATE:
                payment = ""

            line_count = max(1, int(rng.gauss(profile["basket"], 0.9)))
            already_in_basket: set[str] = set()

            for _ in range(line_count):
                category = rng.choices(CATEGORIES, weights=category_weights, k=1)[0]
                pool = products_by_category[category]
                name, _, base_price, cost_ratio, _ = rng.choices(
                    pool, weights=[item[4] for item in pool], k=1
                )[0]
                if name in already_in_basket:
                    continue
                already_in_basket.add(name)

                quantity = max(1, int(rng.gauss(profile["qty"] * customer["appetite"], 0.9)))
                if category == "Grocery":
                    quantity += rng.randint(1, 4)

                unit_price = round(base_price * price_factor * rng.uniform(0.98, 1.03), 2)
                discount = _discount_for(rng, category, customer["customer_type"], day)
                revenue = unit_price * quantity * (1.0 - discount)

                effective_cost_ratio = cost_ratio * cost_factor - region_meta["margin_bias"]
                if category == "Electronics":
                    # Supplier pressure specific to this category.
                    effective_cost_ratio += 0.022 * progress
                cost = base_price * price_factor * effective_cost_ratio * quantity

                rows.append(
                    {
                        "order_id": order_id,
                        "order_date": day.isoformat(),
                        "customer_id": customer["customer_id"],
                        "customer_type": customer["customer_type"],
                        "product_id": PRODUCT_IDS[name],
                        "product_name": name,
                        "category": category,
                        "region": customer["region"],
                        "sales_channel": channel,
                        "quantity": quantity,
                        "unit_price": round(unit_price, 2),
                        "discount": discount,
                        "revenue": round(revenue, 2),
                        "cost": round(cost, 2),
                        "profit": round(revenue - cost, 2),
                        "payment_method": payment,
                        "promotion": campaign_name,
                    }
                )
    return rows


FIELDNAMES = [
    "order_id",
    "order_date",
    "customer_id",
    "customer_type",
    "product_id",
    "product_name",
    "category",
    "region",
    "sales_channel",
    "quantity",
    "unit_price",
    "discount",
    "revenue",
    "cost",
    "profit",
    "payment_method",
    "promotion",
]


def write_dataset(path: Path = OUTPUT_PATH) -> Path:
    rows = generate_rows()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    path = write_dataset()
    with path.open(encoding="utf-8") as handle:
        line_count = sum(1 for _ in handle) - 1
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"{COMPANY}: wrote {line_count:,} order lines to {path} ({size_mb:.1f} MB)")
    print(f"Period {START_DATE.isoformat()} to {END_DATE.isoformat()}, seed {SEED}")


if __name__ == "__main__":
    main()
