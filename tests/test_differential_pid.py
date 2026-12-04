"""
Differential test: the controller's rule against Yield Basis' own PID.vy (yb-core master,
contracts/net_pressure/PID.vy), deployed side by side and fed the same inputs.

Both read the same net-pressure and market-rate mocks; PID.vy's sink is a gauge mock holding
the same amount the scrvUSD vault mock shows. Over random gains, sizes, pressures and time
steps the two must agree exactly, step by step, on the integral, the filtered derivative, the
remembered pressure and the rate. Any slip made while carrying the rule over would show here.
"""
from pathlib import Path

import boa
import pytest
from hypothesis import HealthCheck, given, settings
import hypothesis.strategies as st

from test_scrvusd_controller import kit, PRECISION, FRACTION   # noqa: F401  (kit is a fixture)


PID_VY = str(Path(__file__).resolve().parent / "yb" / "PID.vy")

GAUGE_MOCK = """
# pragma version 0.4.3
last_rate: public(uint256)
tvl: public(uint256)
@deploy
def __init__(t: uint256):
    self.tvl = t
@external
def set_reward_rate(rate: uint256):
    self.last_rate = rate
@external
@view
def tvl_ema() -> uint256:
    return self.tvl
"""

SINK_MOCK = """
# pragma version 0.4.3
@external
@view
def get_virtual_price() -> uint256:
    return 10**18
"""

PID_SPLITTER_MOCK = """
# pragma version 0.4.3
pid: public(address)
@deploy
def __init__(p: address):
    self.pid = p
"""


@pytest.fixture(scope="module")
def pid_kit():
    return dict(pid=boa.load_partial(PID_VY), gauge=boa.loads_partial(GAUGE_MOCK),
                sink=boa.loads_partial(SINK_MOCK), splitter=boa.loads_partial(PID_SPLITTER_MOCK))


SEEN = dict(steps=0, both_reverted=0, rate_positive=0, integral_positive=0, derivative_nonzero=0)
BIG = 10**24
gain = st.one_of(st.integers(-BIG, BIG), st.integers(-100 * 10**18, 3000 * 10**18))
pos = st.one_of(st.integers(0, BIG), st.integers(0, 100 * 10**18))
wild_st = st.tuples(gain, gain, gain, gain,                        # ff, kp, ki, kd
                    pos, pos,                                      # max_integral, sink_cap
                    st.one_of(st.integers(0, BIG), st.integers(0, 5 * 10**18)),       # dead_band
                    st.one_of(st.integers(1, BIG), st.integers(10**15, 10**19)),      # sink_per_offer
                    st.one_of(st.integers(1, 10**9), st.integers(600, 7 * 86400)))    # d_filter_time
# gains of the kind in use (all positive, an offer above 1x within reach): the stream runs in most steps
usual_st = st.tuples(st.integers(0, 3 * 10**18), st.integers(0, 100 * 10**18), st.integers(0, 3000 * 10**18), st.integers(0, 10**18),
                     st.integers(0, 5 * 10**18), st.integers(10**18, 50 * 10**18),
                     st.integers(10**18, 3 * 10**18), st.integers(10**17, 2 * 10**18), st.integers(600, 86400))
gains_st = st.one_of(wild_st, usual_st)
step_st = st.tuples(st.one_of(st.integers(-10**27, 10**27), st.integers(0, 10**25)),  # net pressure
                    st.one_of(st.integers(1, 10**27), st.integers(10**22, 10**25)),   # half-TVL
                    st.one_of(st.integers(0, 400 * 86400), st.integers(0, 86400)),    # seconds
                    st.integers(0, 10**18))                                           # market rate


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
@given(gains=gains_st, size=st.one_of(st.integers(0, 10**27), st.integers(10**21, 10**25)),
       steps=st.lists(step_st, min_size=1, max_size=10), regain=st.one_of(st.none(), gains_st))
def test_rule_agrees_with_pid_vy(kit, pid_kit, accts, gains, size, steps, regain):
    admin = accts[0]
    with boa.env.anchor():
        crvusd = kit["token"].deploy("crvUSD", "crvUSD", 18)
        np = kit["np"].deploy(0, 1)
        mr = kit["mr"].deploy(0)
        fd = kit["fd"].deploy()
        lt = boa.env.generate_address()

        # Yield Basis' PID.vy with a gauge holding `size`
        f1 = kit["factory"].deploy(kit["agg"].deploy().address)
        gauge = pid_kit["gauge"].deploy(size)
        pid = pid_kit["pid"].deploy(crvusd.address, f1.address, np.address, mr.address, fd.address, admin)
        f1.set_fee_receiver(pid_kit["splitter"].deploy(pid.address).address)

        # the controller with a scrvUSD vault showing `size`
        f2 = kit["factory"].deploy(kit["agg"].deploy().address)
        vault = kit["vault"].deploy(size)
        handler = kit["handler"].deploy(crvusd.address, vault.address)
        ctl = kit["ctl"].deploy(crvusd.address, f2.address, np.address, mr.address, fd.address,
                                vault.address, handler.address, FRACTION, admin)
        f2.set_fee_receiver(kit["splitter"].deploy(ctl.address).address)

        with boa.env.prank(admin):
            pid.set_pressure_lts([lt]); ctl.set_pressure_lts([lt])
            pid.set_gauge(gauge.address, pid_kit["sink"].deploy().address)
            pid.set_gains(*gains); ctl.set_gains(*gains)

        for i, (net, half, dt, market) in enumerate(steps):
            if regain is not None and i == len(steps) // 2:
                with boa.env.prank(admin):
                    pid.set_gains(*regain); ctl.set_gains(*regain)
            np.set(net, half)
            mr.eval(f"self.r = {market}")
            boa.env.time_travel(seconds=dt)
            ours = theirs = None
            try:
                pid.trigger()
            except Exception as e:                      # e.g. an overflow at absurd values
                theirs = type(e).__name__
            try:
                ctl.trigger()
            except Exception as e:
                ours = type(e).__name__
            assert (ours is None) == (theirs is None), f"step {i}: PID.vy {theirs}, controller {ours}"
            if ours:
                SEEN["both_reverted"] += 1
                break
            SEEN["steps"] += 1
            SEEN["rate_positive"] += ctl.rate() > 0
            SEEN["integral_positive"] += ctl.integral() > 0
            SEEN["derivative_nonzero"] += ctl.d_pressure() != 0
            assert ctl.integral() == pid.integral(), f"step {i}: integral"
            assert ctl.d_pressure() == pid.d_pressure(), f"step {i}: derivative"
            assert ctl.prev_pressure() == pid.prev_pressure(), f"step {i}: pressure"
            assert ctl.active() == pid.active(), f"step {i}: active"
            assert ctl.rate() == gauge.last_rate(), f"step {i}: rate {ctl.rate()} vs PID.vy {gauge.last_rate()}"
            assert ctl.last_ts() == pid.last_ts(), f"step {i}: clock"


def test_differential_was_not_vacuous():
    print("\nDIFFERENTIAL", SEEN)
    assert SEEN["steps"] > 800 and SEEN["rate_positive"] > 100 and SEEN["integral_positive"] > 100 and SEEN["derivative_nonzero"] > 300, SEEN
