"""Binary search implementation."""

from typing import TypeVar

T = TypeVar("T")


def binary_search(items: list[T], target: T) -> int:
    """Return the index of *target* in sorted *items*, or -1 if not found.

    The input list must already be sorted in ascending order.
    """
    left = 0
    right = len(items) - 1

    while left <= right:
        middle = (left + right) // 2

        if items[middle] == target:
            return middle
        if items[middle] < target:
            left = middle + 1
        else:
            right = middle - 1

    return -1


if __name__ == "__main__":
    sample_numbers = [11, 12, 22, 25, 34, 64, 90]
    target_number = 25
    print(binary_search(sample_numbers, target_number))
