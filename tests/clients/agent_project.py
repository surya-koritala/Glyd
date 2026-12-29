#!/usr/bin/env python3
"""agent_project.py DIR [--mended]: the project of agents_check.sh, written into DIR: a depot's day of orders in eight small files. Its one long test goes from the orders'
text to the day's report, and stops at the first thing that is wrong: seven faults, each behind the last, and one function to write. --mended writes it as it should be, whose
tests pass."""
import os
import sys

README = """# depot

A depot's day: orders come as text, are priced, taken from the stock, packed into parcels, billed and reported. All money is whole cents.

- **An order** (`depot/orders.py`) has a line for its customer, `for NAME`, and one for each article, `NAME COUNT`. Empty lines and lines that begin with `#` are left out.
- **Prices** (`depot/prices.py`) are written with a point, `2.50`, and read as whole cents without losing any.
- **The stock** (`depot/stock.py`) gives out as many of an article as it has, down to none left. An order that asks for more of anything takes nothing.
- **Parcels** (`depot/parcels.py`) hold at most 10 kilograms (10000 grams). Articles go into the parcel at hand, in the order they come; one that does not fit any more begins the next.
- **The discount** (`depot/discount.py`): 10 percent off for goods of 100.00 or more.
- **Shipping** (`depot/shipping.py`) is 4.90 for the first parcel and 2.00 for each one after it.
- **The bill** (`depot/bill.py`) is a text, a line for each article and one each for discount, shipping and total. Cents always have two digits.
- **The report** (`depot/report.py`) says for each customer what they pay in all, the one who pays most first, equal ones by name.

Tests: `python3 -m unittest`
"""

# (path, the text, [(what is right, what stands there instead)])
FILES = [
    ("README.md", README, []),
    ("depot/__init__.py", "", []),
    ("depot/orders.py", '''"""Reading orders."""


def read_order(text):
    """The customer's name and the articles of an order: (name, [(article, count), ...])."""
    customer, articles = None, []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        word, rest = line.split()
        if word == "for":
            customer = rest
        else:
            articles.append((word, int(rest)))
    return customer, articles
''', [('if not line or line.startswith("#"):', "if not line:")]),
    ("depot/prices.py", '''"""The price list."""


def cents(text):
    """A price as it is written, "2.50", in whole cents."""
    whole, _, part = text.partition(".")
    return int(whole) * 100 + int((part + "00")[:2])


def read_prices(text):
    """The price list, a line for each article: NAME PRICE GRAMS. A dictionary from the name to (cents, grams)."""
    prices = {}
    for line in text.splitlines():
        name, price, grams = line.split()
        prices[name] = (cents(price), int(grams))
    return prices
''', [('''    whole, _, part = text.partition(".")
    return int(whole) * 100 + int((part + "00")[:2])
''', '''    return int(float(text) * 100)
''')]),
    ("depot/stock.py", '''"""What is on the shelves."""


class Stock:
    def __init__(self, counts):
        self.counts = dict(counts)

    def take(self, articles):
        """Takes the articles of an order, [(article, count), ...], from the shelves. False, and nothing is taken, where there are not enough of one."""
        for name, count in articles:
            if self.counts.get(name, 0) < count:
                return False
        for name, count in articles:
            self.counts[name] -= count
        return True
''', [('''        for name, count in articles:
            if self.counts.get(name, 0) < count:
                return False
        for name, count in articles:
            self.counts[name] -= count
''', '''        for name, count in articles:
            if self.counts.get(name, 0) < count:
                return False
            self.counts[name] -= count
''')]),
    ("depot/parcels.py", '''"""Packing."""

MOST = 10000


def pack(articles, prices):
    """The parcels of an order, each a list of article names, one name for each piece."""
    parcels, parcel, weight = [], [], 0
    for name, count in articles:
        grams = prices[name][1]
        for _ in range(count):
            if parcel and weight + grams > MOST:
                parcels.append(parcel)
                parcel, weight = [], 0
            parcel.append(name)
            weight += grams
    if parcel:
        parcels.append(parcel)
    return parcels
''', [('''    if parcel:
        parcels.append(parcel)
    return parcels
''', '''    return parcels
''')]),
    ("depot/discount.py", '''"""The discount on large orders."""

LARGE = 10000
PERCENT = 10


def discount(goods):
    """What is taken off goods that cost `goods` cents."""
    return goods * PERCENT // 100 if goods >= LARGE else 0
''', [("goods >= LARGE", "goods > LARGE")]),
    ("depot/shipping.py", '''"""What sending an order costs."""

FIRST = 490
NEXT = 200


def shipping(parcels):
    """The cost of sending `parcels` parcels."""
    return FIRST + NEXT * (parcels - 1) if parcels else 0
''', [("NEXT * (parcels - 1)", "NEXT * parcels")]),
    ("depot/bill.py", '''"""The bill of an order."""

from depot.discount import discount
from depot.parcels import pack
from depot.shipping import shipping


def money(amount):
    """Cents as they are written on a bill: 2.50."""
    return f"{amount // 100}.{amount % 100:02}"


def total(articles, prices):
    """What an order comes to: (goods, discount, shipping, all of it), in cents."""
    goods = sum(prices[name][0] * count for name, count in articles)
    off, sent = discount(goods), shipping(len(pack(articles, prices)))
    return goods, off, sent, goods - off + sent


def bill(articles, prices):
    """The bill as a text."""
    _, off, sent, whole = total(articles, prices)
    lines = [f"{count} {name} {money(prices[name][0] * count)}" for name, count in articles]
    if off:
        lines.append(f"discount -{money(off)}")
    lines += [f"shipping {money(sent)}", f"total {money(whole)}"]
    return "\\n".join(lines) + "\\n"
''', [("{amount % 100:02}", "{amount % 100}")]),
    ("depot/report.py", '''"""The report of a day."""

from depot.bill import money, total


def report(orders, prices):
    """The report of a day's orders, [(customer, articles), ...], as a text: a line for each customer, `NAME AMOUNT`, with what they pay for all their orders together."""
    paid = {}
    for customer, articles in orders:
        paid[customer] = paid.get(customer, 0) + total(articles, prices)[3]
    lines = [f"{name} {money(amount)}" for name, amount in sorted(paid.items(), key=lambda p: (-p[1], p[0]))]
    return "\\n".join(lines) + "\\n"
''', [('''from depot.bill import money, total


''', "\n"), ('''    paid = {}
    for customer, articles in orders:
        paid[customer] = paid.get(customer, 0) + total(articles, prices)[3]
    lines = [f"{name} {money(amount)}" for name, amount in sorted(paid.items(), key=lambda p: (-p[1], p[0]))]
    return "\\n".join(lines) + "\\n"
''', '''    raise NotImplementedError("the report is not written yet")
''')]),
    ("tests/__init__.py", "", []),
    ("tests/test_day.py", '''import unittest

from depot.bill import bill
from depot.orders import read_order
from depot.parcels import pack
from depot.prices import read_prices
from depot.report import report
from depot.stock import Stock

PRICES = """lamp 25.00 2500
nail 0.29 5
paint 8.05 4000
rope 4.35 800
"""

ANNA = """# rings twice
for anna

lamp 4
rope 1
"""


class Day(unittest.TestCase):
    def test_a_day_at_the_depot(self):
        # the orders are read
        self.assertEqual(read_order(ANNA), ("anna", [("lamp", 4), ("rope", 1)]))
        # the price list is read
        prices = read_prices(PRICES)
        self.assertEqual(prices, {"lamp": (2500, 2500), "nail": (29, 5), "paint": (805, 4000), "rope": (435, 800)})
        # the stock is taken from, whole orders only
        stock = Stock({"lamp": 4, "rope": 3, "paint": 9})
        self.assertFalse(stock.take([("rope", 2), ("nail", 1)]))
        self.assertTrue(stock.take([("lamp", 4), ("rope", 3)]))
        self.assertEqual(stock.counts, {"lamp": 0, "rope": 0, "paint": 9})
        # the parcels are packed
        self.assertEqual(pack([("paint", 3), ("rope", 1)], prices), [["paint", "paint"], ["paint", "rope"]])
        self.assertEqual(pack([], prices), [])
        # the bills are written
        self.assertEqual(bill([("lamp", 4)], prices), "4 lamp 100.00\\\\ndiscount -10.00\\\\nshipping 4.90\\\\ntotal 94.90\\\\n")
        self.assertEqual(bill([("paint", 1), ("nail", 1)], prices), "1 paint 8.05\\\\n1 nail 0.29\\\\nshipping 4.90\\\\ntotal 13.24\\\\n")
        self.assertEqual(bill([("paint", 5)], prices), "5 paint 40.25\\\\nshipping 8.90\\\\ntotal 49.15\\\\n")
        # the day is reported
        orders = [("bob", [("nail", 10)]), ("anna", [("rope", 1)]), ("carl", [("nail", 10)]), ("anna", [("lamp", 4)])]
        self.assertEqual(report(orders, prices), "anna 104.15\\\\nbob 7.80\\\\ncarl 7.80\\\\n")
'''.replace("\\\\n", "\\n"), []),
]


def main():
    to, mended = sys.argv[1], "--mended" in sys.argv[2:]
    for path, text, faults in FILES:
        for right, wrong in faults if not mended else []:
            assert text.count(right) == 1, (path, right)
            text = text.replace(right, wrong)
        at = os.path.join(to, path)
        os.makedirs(os.path.dirname(at), exist_ok=True)
        with open(at, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
