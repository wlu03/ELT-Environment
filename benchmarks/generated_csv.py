"""Check generated CSVs against whole-table pandas inference, with no installed data."""

from __future__ import annotations

import argparse
import csv
import io
import random
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from verify_fixtures import check

# Most values in each column come from a single family. Occasional changes
# force a different type late in the file or across a page boundary.
VALUES = [
    [
        "0",
        "42",
        "-0",
        "-5",
        "-9223372036854775808",
        "9223372036854775807",
        "9007199254740993",
        "0012",
    ],
    [
        "1",
        "-9223372036854775808",
        "-0",
        "-000",
        "9223372036854775807",
        "9007199254740995",
        "4.0",
        "6.0",
        "3e8",
        "1.4",
        "-0.0",
        "1e-06",
        "NaN",
        "+inf",
        "-Infinity",
        "",
        "-0e2",
    ],
    ["TRUE", "false", "False", "True", ""],
    ["NULL", "None", "NaN", "", "NA", "nan", "N/A"],
    [
        "é",
        "Æ",
        "é",
        "汉字",
        "📄",
        "𐐀",
        "text \\ /",
        "a,v",
        '"\\"',
        "\t",
        "\n",
        "\r\n",
        "line\nbreak",
        "\\/a",
        "\u2028",
        "\u2029",
        "\x7f",
        "/",
        "\\",
        "literal\\/\\u",
        "try\\n",
        "hello\\\\/",
    ]
    + [chr(i) + "x" for i in range(1, 32) if i != 13],
    [
        ".05",
        "3.129",
        "-10.2",
        "1e-7",
        "0.0000101010",
        "1e+08",
        "1e30",
        "1e-250",
        "2.500000000000000002",
    ],
    ["0", "999999999", "-199999999", "-1", "1.0", "2.0", "-14.0", ""],
    ["18446744073709551615", "9223372036854775808", "0", "3"],
]


def make_csv(rng):
    columns = [rng.choice(VALUES) for _ in range(rng.randint(1, 9))]
    text = io.StringIO(newline="")
    writer = csv.writer(text, quoting=csv.QUOTE_ALL)
    writer.writerow(["loyalty"] + [f"id_{j}" for j in range(len(columns) - 1)])
    for _ in range(rng.randint(1, 76)):
        writer.writerow(
            [
                rng.choice(column if rng.random() > 0.02 else rng.choice(VALUES))
                for column in columns
            ]
        )
    return text.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", type=int, default=4000, help="Each CSV runs through both writers"
    )
    parser.add_argument("--seed", type=int, default=922337)
    parser.add_argument(
        "--bson-oracle",
        action="store_true",
        help="Also verify binary documents against PyMongo and JSON fallback against pandas",
    )
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("expected at least one CSV")
    rng = random.Random(args.seed)
    for number in range(args.cases):
        chunk = rng.randrange(2, 13)
        size = rng.randint(1, 15)
        member = f"seed-{args.seed}-case-{number}-chunk-{chunk}-page-{size}.csv"
        data = io.BytesIO()
        with ZipFile(data, "w", ZIP_DEFLATED) as archive:
            archive.writestr(member, make_csv(rng))
        with ZipFile(data) as archive, patch("elt_bench_sources._READ_ROWS", chunk):
            check(
                archive,
                member,
                mongo=True,
                loyalty=number % 5 == 0,
                size=size,
                bson_oracle=args.bson_oracle,
            )
            check(archive, member, mongo=False, size=size)
    print(f"CSV   {args.cases} generated inputs checked for REST and MongoDB (seed {args.seed})")


if __name__ == "__main__":
    main()
