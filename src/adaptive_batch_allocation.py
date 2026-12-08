import numpy as np

def dhondt_allocation(total_budget, parties, votes, max_seats_per_party):
    """
    Allocate an integer budget using the D'Hondt divisor method.

    Args:
        total_budget:
            Total number of seats/resources to allocate.
        parties:
            List of party identifiers.
        votes:
            List of non-negative real vote totals corresponding to parties.
        max_seats_per_party:
            Maximum number of seats any party may receive.
            If None, no upper limit is enforced.

    Returns:
        allocation:
            Dictionary mapping each party to its allocated budget.
        allocation_array:
            NumPy array containing the allocation in the same order as
            the input parties.
    """
    votes = np.asarray(votes, dtype=float)
    num_parties = len(parties)
    seats = np.zeros(num_parties, dtype=int)
    for _ in range(total_budget):
        quotients = np.where(votes > 0, votes / (seats + 1), -np.inf)
        # Parties that have reached the maximum cannot receive more seats.
        if max_seats_per_party is not None:
            quotients[seats >= max_seats_per_party] = -np.inf
        # No eligible parties remain.
        if np.all(np.isneginf(quotients)):
            break
        winner = np.argmax(quotients)
        seats[winner] += 1
    allocation = {
        party: int(seat_count)
        for party, seat_count in zip(parties, seats)
    }
    return allocation, seats


def hamilton_allocation(total_budget, parties, votes, max_seats_per_party):
    """
    Allocate an integer budget using the Hamilton (Largest Remainder) method.

    Args:
        total_budget:
            Total number of seats/resources to allocate.
        parties:
            List of party identifiers.
        votes:
            List of non-negative real vote totals corresponding to parties.
        max_seats_per_party:
            Maximum number of seats any party may receive.
            If None, no upper limit is enforced.

    Returns:
        allocation:
            Dictionary mapping each party to its allocated budget.
        allocation_array:
            NumPy array containing the allocation in the same order as
            the input parties.
    """
    votes = np.asarray(votes, dtype=float)
    num_parties = len(parties)
    seats = np.zeros(num_parties, dtype=int)

    # allocate lower quotas
    quotas = total_budget * votes / np.sum(votes)
    seats = np.floor(quotas).astype(int)
    remainders = quotas - seats
    if max_seats_per_party is not None:
        seats = np.minimum(seats, max_seats_per_party)
    remaining_budget = total_budget - np.sum(seats)

    # Allocate remaining seats to parties with the largest remainders.
    while remaining_budget > 0:
        eligible = np.ones(num_parties, dtype=bool)
        if max_seats_per_party is not None:
            eligible = seats < max_seats_per_party
        if not np.any(eligible):
            break
        eligible_remainders = np.where(eligible, remainders, -np.inf)
        winner = np.argmax(eligible_remainders)
        seats[winner] += 1
        remainders[winner] = -np.inf
        remaining_budget -= 1
    allocation = {
        party: int(seat_count)
        for party, seat_count in zip(parties, seats)
    }

    return allocation, seats



def random_proportional_allocation(total_budget, parties, votes, max_seats_per_party):
    """
    Allocate an integer budget by first assigning proportional lower quotas
    and then randomly distributing the remaining budget.

    Args:
        total_budget:
            Total number of seats/resources to allocate.
        parties:
            List of party identifiers.
        votes:
            List of non-negative real vote totals corresponding to parties.
        max_seats_per_party:
            Maximum number of seats any party may receive.
            If None, no upper limit is enforced.

    Returns:
        allocation:
            Dictionary mapping each party to its allocated budget.
        allocation_array:
            NumPy array containing the allocation in the same order as
            the input parties.
    """
    votes = np.asarray(votes, dtype=float)
    num_parties = len(parties)

    # allocate lower quotas.
    quotas = total_budget * votes / np.sum(votes)
    seats = np.floor(quotas).astype(int)
    if max_seats_per_party is not None:
        seats = np.minimum(seats, max_seats_per_party)
    remaining_budget = total_budget - np.sum(seats)

    # Randomly allocate remaining seats among eligible parties.
    while remaining_budget > 0:
        eligible = np.ones(num_parties, dtype=bool)
        if max_seats_per_party is not None:
            eligible = seats < max_seats_per_party
        if not np.any(eligible):
            break
        eligible_parties = np.where(eligible)[0]
        winner = np.random.choice(eligible_parties)
        seats[winner] += 1
        remaining_budget -= 1
    allocation = {
        party: int(seat_count)
        for party, seat_count in zip(parties, seats)
    }

    return allocation, seats


def manual_cutoff(total_budget, lower_bound, upper_bound, parties, max_seats_per_party):
    """
    Allocate the budget equally among parties between lower_bound and
    upper_bound (inclusive).

    If all parties within the interval reach their maximum allocation
    and budget remains, distribute the remaining budget among all
    parties sequentially, one resource at a time, in input order.

    Args:
        total_budget:
            Total number of resources to allocate.
        lower_bound:
            Index of the first party to receive the initial allocation.
        upper_bound:
            Index of the last party to receive the initial allocation.
        parties:
            List of party identifiers.
        max_seats_per_party:
            Maximum number of resources any party may receive.
            If None, no upper limit is enforced.

    Returns:
        allocation:
            Dictionary mapping each party to its allocated budget.
        allocation_array:
            NumPy array containing the allocation in the same order as
            the input parties.
    """
    num_parties = len(parties)
    seats = np.zeros(num_parties, dtype=int)

    # Divide budget equally among selected parties.
    selected_parties = np.arange(lower_bound, upper_bound + 1)
    resources_per_party = total_budget // len(selected_parties)
    if max_seats_per_party is not None:
        resources_per_party = min(resources_per_party, max_seats_per_party)
    seats[selected_parties] = resources_per_party

    # Distribute remaining resources sequentially among all parties.
    remaining_budget = total_budget - np.sum(seats)
    while remaining_budget > 0:
        allocated = False
        for i in range(num_parties):
            if remaining_budget == 0:
                break
            if max_seats_per_party is not None and seats[i] >= max_seats_per_party:
                continue
            seats[i] += 1
            remaining_budget -= 1
            allocated = True
        if not allocated:
            break
    allocation = {
        party: int(seat_count)
        for party, seat_count in zip(parties, seats)
    }
    return allocation, seats