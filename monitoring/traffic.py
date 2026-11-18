"""Replay historical forecast requests at a fixed rate."""

import argparse
import itertools
import json
import math
from time import perf_counter, sleep
from urllib.parse import urlencode
from urllib.request import urlopen


WEEKS = {
    "before": ("2020-02-01", "2020-02-08", "2020-02-15", "2020-02-22", "2020-02-29"),
    "after": ("2020-03-28", "2020-04-04", "2020-04-11", "2020-04-18", "2020-04-25"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=WEEKS)
    parser.add_argument("--url", default="http://127.0.0.1:8888")
    parser.add_argument("--duration", type=int, default=75, help="Replay duration in seconds")
    parser.add_argument("--rate", type=int, default=4, help="Weekly requests per second")
    args = parser.parse_args()
    if args.duration < 1 or args.rate < 1:
        parser.error("duration and rate must be positive")

    started = perf_counter()
    latencies = []
    hourly_values = 0
    for number, week in enumerate(itertools.cycle(WEEKS[args.period])):
        if number >= args.duration * args.rate:
            break
        sleep(max(0, started + number / args.rate - perf_counter()))
        request_start = perf_counter()
        query = urlencode({"week": week})
        with urlopen(f"{args.url.rstrip('/')}/forecast?{query}", timeout=10) as response:
            forecast = json.load(response)
        if forecast["week"] != week or len(forecast["hours"]) != 168:
            raise ValueError(f"Unexpected forecast response for {week}")
        latencies.append(perf_counter() - request_start)
        hourly_values += len(forecast["hours"])

    elapsed = perf_counter() - started
    p95 = sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1]
    print(f"{args.period}: {len(latencies)} weekly responses, {hourly_values} hourly values, "
          f"{len(latencies) / elapsed:.2f} weekly responses/s, client p95 {p95 * 1000:.2f} ms")


if __name__ == "__main__":
    main()
