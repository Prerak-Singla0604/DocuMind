from backend.core.security import FixedWindowRateLimiter


def test_fixed_window_resets_each_window():
    now = [120.0]
    limiter = FixedWindowRateLimiter(clock=lambda: now[0])

    assert [limiter.hit("k", 2)[0] for _ in range(3)] == [True, True, False]
    assert limiter.hit("k", 2)[1] == 60

    now[0] = 180.0  # next window
    assert limiter.hit("k", 2) == (True, 60)


def test_keys_are_counted_independently():
    limiter = FixedWindowRateLimiter(clock=lambda: 0.0)

    assert limiter.hit("a", 1)[0] and limiter.hit("b", 1)[0]
    assert not limiter.hit("a", 1)[0]
