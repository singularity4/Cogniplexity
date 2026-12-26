#!/usr/bin/env python3
"""
random_sample.py - random task sampler for Cogniplexity

Part of Cogniplexity.

Input
    pools_by_class   one sequence of item identifiers per class
    task_size        number of items in a task

Algorithm
    1. Sample how many items come from each class, uniformly over all splits of task_size.
    2. Sample that many identifiers from the pool of each class, without replacement.
    3. Randomise the order of the items.
    Tasks are sampled independently. Random numbers come from the operating system.

Output
    sample_tasks    the tasks, as lists of identifier and class pairs
    write_tasks   the same tasks written to tasks.csv: task number, position, identifier, class

Run
    python3 random_sample.py     measures the uniformity of the sampled splits

Requirements
    python >= 3.10; scipy for measure_uniformity
"""

from __future__ import annotations

import csv
import random
from collections.abc import Iterable, Sequence


def make_generator() -> random.SystemRandom:
    """Return the source of random numbers, read from the operating system."""
    return random.SystemRandom()


def sample_composition(number_of_classes: int, task_size: int,
                     generator: random.Random) -> list[int]:
    """Return the number of items of each class in one task, one count per class in the order the
    classes are given. All splits of task_size are equally likely, including those that leave a
    class empty."""
    if number_of_classes < 1:
        raise ValueError("a task needs at least one class")
    if task_size < 0:
        raise ValueError("the size of a task cannot be negative")
    if number_of_classes == 1:
        return [task_size]

    number_of_positions = task_size + number_of_classes - 1
    divider_positions = sorted(generator.sample(range(number_of_positions),
                                                number_of_classes - 1))
    boundaries = [-1, *divider_positions, number_of_positions]
    return [boundaries[index + 1] - boundaries[index] - 1 for index in range(number_of_classes)]


def sample_task(pools_by_class: dict[str, Sequence], task_size: int, generator: random.Random,
              exclude_identifiers: Iterable = ()) -> list[tuple]:
    """Return one task: identifier and class pairs in random order, sampled without
    replacement from the pools. The identifiers in exclude_identifiers are removed from the pools
    first."""
    excluded = set(exclude_identifiers)
    unseen_by_class = {class_name: [identifier for identifier in pool if identifier not in excluded]
                       for class_name, pool in pools_by_class.items()}

    class_names = sorted(unseen_by_class)
    composition = sample_composition(len(class_names), task_size, generator)

    for class_name, count in zip(class_names, composition):
        if count > len(unseen_by_class[class_name]):
            raise ValueError(f"the task needs {count} items of class {class_name}, "
                             f"and {len(unseen_by_class[class_name])} are available")

    task = []
    for class_name, count in zip(class_names, composition):
        task.extend((identifier, class_name)
                    for identifier in generator.sample(unseen_by_class[class_name], count))
    generator.shuffle(task)
    return task


def sample_tasks(pools_by_class: dict[str, Sequence], task_size: int, number_of_tasks: int,
                 generator: random.Random, new_items_only: bool = False) -> list[list[tuple]]:
    """Return number_of_tasks tasks, sampled independently. With new_items_only, the
    identifiers already sampled are excluded from the later tasks."""
    # new_items_only False: an identifier can appear in more than one task. True: it cannot.
    tasks, sampled_identifiers = [], set()
    for _ in range(number_of_tasks):
        task = sample_task(pools_by_class, task_size, generator,
                           sampled_identifiers if new_items_only else ())
        if new_items_only:
            sampled_identifiers.update(identifier for identifier, _ in task)
        tasks.append(task)
    return tasks


def write_tasks(tasks: list[list[tuple]], file_name: str) -> None:
    """Write the tasks to file_name as CSV, one row per item: task number, position in the task,
    identifier, class."""
    with open(file_name, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["task", "position", "identifier", "class"])
        for task_number, task in enumerate(tasks, start=1):
            for position, (identifier, class_name) in enumerate(task, start=1):
                writer.writerow([task_number, position, identifier, class_name])


def measure_uniformity(task_size: int = 12, number_of_tasks: int = 200_000,
                       generator: random.Random | None = None) -> dict:
    """Sample tasks of two classes and test the counts of the first class against the uniform
    distribution with a chi-square goodness-of-fit test. Returns the observed counts, the expected
    count, the statistic and the p-value."""
    from scipy.stats import chisquare

    generator = generator or make_generator()
    observed_counts = [0] * (task_size + 1)
    for _ in range(number_of_tasks):
        observed_counts[sample_composition(2, task_size, generator)[0]] += 1

    expected_count = number_of_tasks / (task_size + 1)
    chi_square, p_value = chisquare(observed_counts, [expected_count] * (task_size + 1))
    return {"observed_counts": observed_counts, "expected_count": expected_count,
            "chi_square": float(chi_square), "p_value": float(p_value)}


if __name__ == "__main__":
    measurement = measure_uniformity()
    print(f"counts of the first class over {sum(measurement['observed_counts']):,} tasks "
          f"of {len(measurement['observed_counts']) - 1}")
    for count, number_of_tasks_with_count in enumerate(measurement["observed_counts"]):
        print(f"  {count:2d}  {number_of_tasks_with_count:7,d}")
    print(f"expected per count: {measurement['expected_count']:,.0f}")
    print(f"chi-square {measurement['chi_square']:.1f}, p = {measurement['p_value']:.3f}")
