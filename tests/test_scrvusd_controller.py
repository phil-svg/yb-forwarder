"""
Unit tests for ScrvUSDController, using small inline mocks so the contract is tested in
isolation (same approach as yb-core tests/net_pressure/test_incentive_system.py).

Part 1 is ported from that Yield Basis file: the test bodies and the two reference models
(_pid_reference, _pid_float_model) are theirs, with the FastGauge mock swapped for the scrvUSD
vault mock and `gauge.last_rate()` for `ctl.rate()`. Parts 2-5 cover what the controller adds.
"""
import boa
import pytest
from hypothesis import HealthCheck, given, settings
import hypothesis.strategies as st


PRECISION = 10**18
SECONDS_PER_YEAR = 365 * 86400
FRACTION = 10**18 // 17          # kept slice: 1/17 of what the splitter passes on = 5 % of all fees
# PID.vy's default gains (the controller itself deploys with none): ff, kp, ki, kd,
# max_integral, sink_cap, dead_band, sink_per_offer, d_filter_time.
YB_GAINS = (116 * 10**16, 50 * 10**18, 1988 * 10**18, 49 * 10**15, 293 * 10**16,
            22 * 10**18, 16 * 10**17, 5 * 10**17, 6 * 3600)
H = 5 * 10**23                   # sum of half-TVL used throughout
ASSETS = 10**24                  # crvUSD in scrvUSD -> sink_norm = 2.0


def fresh_tx():
    # The contract's transient cache is cleared per tx; boa does not clear it between calls.
    boa.env.evm.vm.state.clear_transient_storage()


@pytest.fixture(scope="session")
def kit(token, np_mock, mr_mock, fd_mock, vault_mock, handler_mock, factory_mock, agg_mock,
        splitter_mock, pid_mock, lt_mock, pool_mock, ctl_deployer, feesplitter_deployer):
    return dict(token=token, np=np_mock, mr=mr_mock, fd=fd_mock, vault=vault_mock,
                handler=handler_mock, factory=factory_mock, agg=agg_mock, splitter=splitter_mock,
                pid=pid_mock, lt=lt_mock, pool=pool_mock, ctl=ctl_deployer, fs=feesplitter_deployer)


def build(kit, accts, connected=True, gains=YB_GAINS, fraction=FRACTION):
    admin = accts[0]
    crvusd = kit["token"].deploy("crvUSD", "crvUSD", 18)
    np = kit["np"].deploy(0, 0)
    mr = kit["mr"].deploy(35 * 10**15)                 # 3.5% market rate
    fd = kit["fd"].deploy()                            # empty token set -> no conversion
    vault = kit["vault"].deploy(ASSETS)
    handler = kit["handler"].deploy(crvusd.address, vault.address)
    factory = kit["factory"].deploy(kit["agg"].deploy().address)
    ctl = kit["ctl"].deploy(crvusd.address, factory.address, np.address, mr.address, fd.address,
                            vault.address, handler.address, fraction, admin)
    splitter = kit["splitter"].deploy(ctl.address)
    if connected:
        # Connect: install a FeeSplitter-like fee_receiver whose fee_distributor() points back at
        # the controller, so _connected() is true and the controller runs.
        factory.set_fee_receiver(splitter.address)
    with boa.env.prank(admin):
        ctl.set_pressure_lts([boa.env.generate_address()])
        if gains:
            ctl.set_gains(*gains)
        ctl.set_execution_params(3 * 10**18 // 2, 10**12)
    return dict(ctl=ctl, np=np, mr=mr, fd=fd, vault=vault, handler=handler, factory=factory,
                splitter=splitter, crvusd=crvusd, admin=admin, outsider=accts[1])


@pytest.fixture
def env(kit, accts):
    return build(kit, accts)


def _gains(ctl):
    return dict(ff=ctl.feedforward_gain(), kp=ctl.kp(), ki=ctl.ki(), kd=ctl.kd(),
                max_integral=ctl.max_integral(), sink_cap=ctl.sink_cap(),
                dead_band=ctl.dead_band(), sink_per_offer=ctl.sink_per_offer(),
                d_filter_time=ctl.d_filter_time())


# =============================================================================
# Part 1 - ported from Yield Basis' PID tests
# =============================================================================

# --- step vs reference -------------------------------------------------------

def _tdiv(a, b):
    # Truncate toward zero, matching Vyper int256 // (Python // floors); the filtered
    # derivative feeds back signed, so floor-vs-truncate would drift the reference.
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _pid_reference(state, pressure, sink, market_rate, staked_value, dt_secs, g):
    dt_years = dt_secs * PRECISION // SECONDS_PER_YEAR
    error = pressure - sink
    integral = state["I"] + _tdiv(error * dt_years, PRECISION)
    integral = max(0, min(integral, g["max_integral"]))
    state["I"] = integral
    # Filtered derivative: d[k] = (Tf*d[k-1] + Δpressure) / (Tf + dt).
    tf_years = g["d_filter_time"] * PRECISION // SECONDS_PER_YEAR
    dp = pressure - state["prevP"]
    d_pressure = _tdiv((_tdiv(tf_years * state["D"], PRECISION) + dp) * PRECISION, tf_years + dt_years)
    state["D"] = d_pressure
    state["prevP"] = pressure
    target = (_tdiv(g["ff"] * pressure, PRECISION) + _tdiv(g["kp"] * error, PRECISION)
              + _tdiv(g["ki"] * integral, PRECISION) + _tdiv(g["kd"] * max(0, d_pressure), PRECISION))
    target = min(target, g["sink_cap"])                          # signed; clamp only the top
    offer = max(g["dead_band"] + _tdiv(target * PRECISION, g["sink_per_offer"]), PRECISION)
    bonus = (offer - PRECISION) * market_rate // PRECISION if offer > PRECISION else 0
    rate = bonus * staked_value // PRECISION // SECONDS_PER_YEAR
    return rate


def test_step_matches_reference(env):
    ctl, np, mr, vault = (env[k] for k in ("ctl", "np", "mr", "vault"))
    g = _gains(ctl)
    state = dict(I=0, prevP=0, D=0)
    # Sink and stream-scaling value both come from the crvUSD deposited in scrvUSD.
    sink_abs = vault.totalAssets()
    staked_value = sink_abs

    # Activate the controller from a clean slate (net=0 -> prevP=0, I=0, D=0), matching the
    # reference's initial state, so the loop below compares like-for-like.
    np.set(0, H)
    ctl.trigger()
    # (net, dt): a rising ramp that CROSSES the sink (sink_norm = 2.0 here), a big jump over a
    # SINGLE second, then a fall back below the sink to zero pressure - so the run exercises a
    # positive bonus, the 1-block derivative spike, and the drain (offer clamped to 1x -> rate 0).
    prev_p = 0
    for net, dt in [(1 * 10**24, 7200), (3 * 10**24, 7200), (6 * 10**24, 1),
                    (1 * 10**24, 3600), (0, 7200)]:
        np.set(net, H)
        boa.env.time_travel(seconds=dt)
        pressure = (max(0, net) * PRECISION) // H
        sink_norm = sink_abs * PRECISION // H
        expected = _pid_reference(state, pressure, sink_norm, mr.rate(), staked_value, dt, g)
        ctl.trigger()
        assert ctl.d_pressure() == state["D"], f"net={net} dt={dt}: derivative"
        assert ctl.integral() == state["I"], f"net={net} dt={dt}: integral"
        assert ctl.rate() == expected, f"net={net} dt={dt}: {ctl.rate()} != {expected}"
        if dt == 1 and pressure != prev_p:
            # The one-second jump: the raw Δpressure/dt would be enormous; the filter keeps
            # the stored derivative orders of magnitude below it (no spike, no divergence).
            dt_years = dt * PRECISION // SECONDS_PER_YEAR
            raw = abs(pressure - prev_p) * PRECISION // dt_years
            assert abs(ctl.d_pressure()) * 100 < raw
        prev_p = pressure


def test_derivative_converges_to_ramp_slope(env):
    """On a steady ramp (constant Δpressure each equal dt), the filtered derivative
    converges to the true slope Δpressure/dt - no bias from the smoothing."""
    ctl, np = env["ctl"], env["np"]
    dt = 3600
    step_net = 10**22                      # constant net increment per step
    np.set(0, H)
    ctl.trigger()                          # activate the controller from a clean slate
    for i in range(1, 60):                 # >> Tf/dt (=6), so the filter fully converges
        np.set(i * step_net, H)
        boa.env.time_travel(seconds=dt)
        ctl.trigger()

    dp_step = step_net * PRECISION // H     # pressure increment per step (1e18)
    dt_years = dt * PRECISION // SECONDS_PER_YEAR
    true_slope = dp_step * PRECISION // dt_years
    assert abs(ctl.d_pressure() - true_slope) < true_slope // 100   # within 1%


def _pid_float_model(fs, pressure, sink, market, staked_value, dt_secs, g):
    """FLOAT dynamics model, as in Yield Basis' test: PID step with the 6h Astrom-filtered
    derivative and the signed offer floored at 1x. Returns (rate crvUSD/s, target, offer,
    bonus, d_pressure) as floats. Mutates `fs`."""
    SPY = SECONDS_PER_YEAR
    dt = dt_secs / SPY
    ff, kp, ki, kd = g["ff"] / 1e18, g["kp"] / 1e18, g["ki"] / 1e18, g["kd"] / 1e18
    imax, scap = g["max_integral"] / 1e18, g["sink_cap"] / 1e18
    dead, spo = g["dead_band"] / 1e18, g["sink_per_offer"] / 1e18
    tf = g["d_filter_time"] / SPY
    P, S, m = pressure / 1e18, sink / 1e18, market / 1e18
    err = P - S
    I = min(max(fs["I"] + err * dt, 0.0), imax)                  # integral, clamped [0, imax]
    d = (tf * fs["D"] + (P - fs["prevP"])) / (tf + dt)           # Astrom filtered derivative
    fs["I"], fs["D"], fs["prevP"] = I, d, P
    target = ff * P + kp * err + ki * I + kd * max(0.0, d)
    target = min(target, scap)                                   # signed; clamp only the top
    offer = max(1.0, dead + target / spo)                       # signed offer, floored at 1x
    bonus = (offer - 1.0) * m if offer > 1.0 else 0.0           # bonus APR as a fraction
    rate = bonus * staked_value / SPY                           # crvUSD wei/s (staked_value in wei)
    return rate, target, offer, bonus, d


def test_matches_dynamics_model(env):
    """The controller's step reproduces the float dynamics model to fixed-point tolerance,
    across a ramp / crash-spike / decay-to-zero net-pressure path, and the rate is EXACTLY 0
    once the controller wants no sink (offer clamps to 1x)."""
    ctl, np, mr, vault = (env[k] for k in ("ctl", "np", "mr", "vault"))
    g = _gains(ctl)
    staked_value = vault.totalAssets()
    market = mr.rate()
    fs = dict(I=0.0, D=0.0, prevP=0.0)
    np.set(0, H)
    ctl.trigger()                               # activate the controller from a clean slate
    path = [(1 * 10**24, 7200), (3 * 10**24, 7200), (6 * 10**24, 1),
            (1 * 10**24, 3600), (0, 7200), (0, 7200), (0, 30 * 86400)]
    saw_positive = saw_zero = False
    for net, dt in path:
        np.set(net, H)
        boa.env.time_travel(seconds=dt)
        pressure = (max(0, net) * PRECISION) // H
        sink_norm = staked_value * PRECISION // H
        rate_f, _tgt, _off, bonus_f, d_f = _pid_float_model(
            fs, pressure, sink_norm, market, staked_value, dt, g)
        ctl.trigger()
        rate_c = ctl.rate()
        d_c = ctl.d_pressure() / 1e18
        assert abs(d_c - d_f) <= 1e-6 * abs(d_f) + 1e-9, f"net={net} dt={dt}: d {d_c} vs {d_f}"
        assert abs(rate_c - rate_f) <= 1e-6 * abs(rate_f) + 2.0, \
            f"net={net} dt={dt}: rate {rate_c} vs {rate_f}"
        if bonus_f == 0.0:                      # model wants no sink -> contract pays nothing
            assert rate_c == 0, f"net={net}: model bonus 0 but contract rate {rate_c}"
            saw_zero = True
        if rate_c > 0:
            saw_positive = True
    assert saw_positive and saw_zero            # both regimes were exercised


def test_no_bonus_when_no_sink_wanted(env):
    """At zero net pressure with deposits in scrvUSD, the controller wants no sink
    (target < 0), so the rate must be EXACTLY 0 - not `(dead_band-1)*market` forever."""
    ctl, np, vault = (env[k] for k in ("ctl", "np", "vault"))
    assert vault.totalAssets() > 0              # there IS a sink, so a bonus -> rate>0
    np.set(0, H)                                # zero net pressure
    boa.env.time_travel(seconds=7200)
    ctl.trigger()
    assert ctl.rate() == 0                      # ...yet the controller offers 1x -> zero rate
    assert ctl.d_pressure() == 0


def test_integral_is_clamped_both_ways(env):
    """Anti-windup: under lasting strong pressure the integral stops exactly at max_integral;
    once the sink covers the pressure it unwinds, and never below zero."""
    ctl, np = env["ctl"], env["np"]
    np.set(100 * 10**24, H)                     # pressure 200 against a sink of 2
    ctl.trigger()
    for _ in range(3):
        boa.env.time_travel(seconds=30 * 86400)
        ctl.trigger()
    assert ctl.integral() == ctl.max_integral() > 0
    np.set(0, H)                                # no pressure at all
    for _ in range(40):
        boa.env.time_travel(seconds=30 * 86400)
        ctl.trigger()
    assert ctl.integral() == 0


def test_set_gains_rejects_zero_filter_time(env):
    """Tf == 0 is forbidden: it is the derivative denominator floor (Tf + dt), so with the
    same-block dt==0 step allowed, Tf==0 would divide by zero."""
    ctl, admin = env["ctl"], env["admin"]
    g = _gains(ctl)
    args = (g["ff"], g["kp"], g["ki"], g["kd"], g["max_integral"], g["sink_cap"],
            g["dead_band"], g["sink_per_offer"])
    with boa.env.prank(admin):
        with boa.reverts():
            ctl.set_gains(*args, 0)             # Tf == 0 rejected
        ctl.set_gains(*args, 3600)              # any positive Tf accepted
    assert ctl.d_filter_time() == 3600


def test_setters_reject_out_of_bounds(env):
    """Every DAO-set param is magnitude-bounded so the controller's int256 math can't
    overflow-revert and brick trigger(). Values past the ceiling are rejected; the ceiling
    itself is accepted."""
    ctl, admin = env["ctl"], env["admin"]
    BIG = 10**24               # MAX_PARAM / MAX_PARAM_SIGNED
    MAX_TF = 10**9             # MAX_FILTER_TIME (seconds)
    g = _gains(ctl)
    base = [g["ff"], g["kp"], g["ki"], g["kd"], g["max_integral"], g["sink_cap"],
            g["dead_band"], g["sink_per_offer"], g["d_filter_time"]]
    idx = {"ff": 0, "kp": 1, "ki": 2, "kd": 3, "max_integral": 4, "sink_cap": 5,
           "dead_band": 6, "sink_per_offer": 7, "d_filter_time": 8}

    def gains(**over):
        a = list(base)
        for k, v in over.items():
            a[idx[k]] = v
        return a

    with boa.env.prank(admin):
        for k in ("ff", "kp", "ki", "kd"):                   # signed gains: both sides
            with boa.reverts():
                ctl.set_gains(*gains(**{k: BIG + 1}))
            with boa.reverts():
                ctl.set_gains(*gains(**{k: -(BIG + 1)}))
        for k in ("max_integral", "sink_cap", "dead_band", "sink_per_offer"):
            with boa.reverts():
                ctl.set_gains(*gains(**{k: BIG + 1}))
        for k in ("max_integral", "sink_cap"):               # clamps must be >= 0
            with boa.reverts():
                ctl.set_gains(*gains(**{k: -1}))
        with boa.reverts():
            ctl.set_gains(*gains(sink_per_offer=0))
        with boa.reverts():
            ctl.set_gains(*gains(d_filter_time=MAX_TF + 1))
        ctl.set_gains(*gains(ff=BIG, kp=-BIG, ki=BIG, kd=-BIG, max_integral=BIG,
                             sink_cap=BIG, dead_band=BIG, sink_per_offer=BIG,
                             d_filter_time=MAX_TF))
    assert ctl.feedforward_gain() == BIG
    assert ctl.kp() == -BIG
    assert ctl.d_filter_time() == MAX_TF

    with boa.env.prank(admin):
        with boa.reverts():
            ctl.set_execution_params(BIG + 1, 10**12)
        ctl.set_execution_params(BIG, 10**12)
    assert ctl.swap_fee_multiplier() == BIG


def test_extreme_settings_do_not_brick_trigger(env):
    """With every param at its ceiling and extreme inputs, trigger() still runs."""
    ctl, np, vault, admin = (env[k] for k in ("ctl", "np", "vault", "admin"))
    BIG = 10**24
    with boa.env.prank(admin):
        ctl.set_gains(BIG, BIG, BIG, BIG, BIG, BIG, BIG, 1, 1)
    np.set(10**30, 1)
    vault.set(10**30)
    ctl.trigger()
    boa.env.time_travel(seconds=365 * 86400)
    ctl.trigger()
    with boa.env.prank(admin):
        ctl.set_gains(-BIG, -BIG, -BIG, -BIG, 0, 0, 0, BIG, 10**9)
    boa.env.time_travel(seconds=1)
    ctl.trigger()
    assert ctl.rate() == 0


def test_trigger_same_block_last_state_wins(env):
    """Two trigger()s in one block both succeed (dt == 0 is safe because Tf > 0), and the rate
    follows the LAST state in the block, not the first."""
    ctl, np = env["ctl"], env["np"]
    np.set(6 * 10**24, H)
    boa.env.time_travel(seconds=7200)
    ctl.trigger()
    assert ctl.rate() > 0
    np.set(0, H)                                # SAME block: pressure gone
    ctl.trigger()
    assert ctl.rate() == 0


# --- sink EMA (from the FastGauge tests) -------------------------------------

def test_tvl_ema_converges_to_sustained_deposits(env):
    """Held across time, the EMA converges toward the real deposits; a partial reading after
    ~ema_time is between the old and new levels."""
    ctl, np, vault = env["ctl"], env["np"], env["vault"]
    np.set(0, H)
    assert ctl.tvl_ema() == ASSETS
    vault.reward(ASSETS // 1000)                         # the vault is releasing a reward: its size can be read
    vault.set(2 * ASSETS)
    ctl.trigger()                                        # the reading starts here
    assert ctl.tvl_ema() == ASSETS                       # same block: nothing counted yet
    boa.env.time_travel(seconds=ctl.ema_time())          # ~1 - 1/e of the way
    ctl.trigger()
    mid = ctl.tvl_ema()
    assert ASSETS < mid < 2 * ASSETS
    assert abs(mid - (2 * ASSETS - ASSETS * 0.36787944)) < ASSETS // 1000
    for _ in range(20):                                  # long tail -> essentially there
        vault.reward(ASSETS // 1000)                     # (a reward a week keeps the release running)
        boa.env.time_travel(seconds=ctl.ema_time())
        ctl.trigger()
    assert abs(ctl.tvl_ema() - vault.totalAssets()) < ASSETS // 10**3


def test_set_ema_time_access_and_effect(env):
    ctl, admin, outsider = env["ctl"], env["admin"], env["outsider"]
    with boa.env.prank(outsider):
        with boa.reverts():
            ctl.set_ema_time(3600)
    with boa.env.prank(admin):
        with boa.reverts("ema_time"):
            ctl.set_ema_time(0)
        ctl.set_ema_time(7200)
    assert ctl.ema_time() == 7200


def test_set_ema_time_settles_the_average_first(env):
    """A new averaging time counts from now on: the stretch since the last reading is read
    first, with the averaging time it ran under (a week here, not the new second)."""
    ctl, vault, admin = env["ctl"], env["vault"], env["admin"]
    env["vault"].reward(ASSETS // 1000)
    env["np"].set(0, H)
    ctl.trigger()
    a = vault.totalAssets()
    vault.set(2 * a)
    boa.env.time_travel(seconds=86400)
    with boa.env.prank(admin):
        ctl.set_ema_time(1)
    settled = ctl.tvl_ema()
    assert abs(settled - int(ASSETS + (2 * a - ASSETS) * 0.13312210)) < ASSETS // 10**6     # 1 - exp(-1/7) of the way
    ctl.trigger()                               # same block: nothing new to read
    assert ctl.tvl_ema() == settled


# =============================================================================
# Part 2 - paying scrvUSD
# =============================================================================

def _activate(env, net=3 * 10**24):
    """First connected step: sets a rate from a clean slate and pays nothing."""
    env["np"].set(net, H)
    env["ctl"].trigger()
    return env["ctl"].rate()


def test_deploys_with_zero_rate(kit, accts):
    """As deployed (no gains set) the offer is 1x: zero rate whatever the pressure, and the
    reserve is never touched."""
    e = build(kit, accts, gains=None)
    ctl, np, crvusd, vault = e["ctl"], e["np"], e["crvusd"], e["vault"]
    crvusd._mint_for_testing(ctl.address, 10**24)
    for net in (0, 10**24, 10**27, 10**30):
        np.set(net, H)
        boa.env.time_travel(seconds=86400)
        ctl.trigger()
        assert ctl.rate() == 0
    assert crvusd.balanceOf(ctl.address) == 10**24
    assert crvusd.balanceOf(vault.address) == 0


def test_first_step_sets_rate_and_pays_nothing(env):
    ctl, crvusd, vault, handler = (env[k] for k in ("ctl", "crvusd", "vault", "handler"))
    crvusd._mint_for_testing(ctl.address, 10**24)
    boa.env.time_travel(seconds=30 * 86400)      # a long time since deployment
    r1 = _activate(env)
    assert r1 > 0
    assert ctl.active()
    assert crvusd.balanceOf(ctl.address) == 10**24
    assert crvusd.balanceOf(vault.address) == 0 and handler.calls() == 0


def test_pays_rate_times_elapsed_into_scrvusd(env):
    ctl, crvusd, vault, handler = (env[k] for k in ("ctl", "crvusd", "vault", "handler"))
    crvusd._mint_for_testing(ctl.address, 10**24)
    r1 = _activate(env)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    paid = r1 * 3600
    assert 0 < paid < 10**24
    assert crvusd.balanceOf(vault.address) == paid          # through the RewardsHandler ...
    assert crvusd.balanceOf(handler.address) == 0           # ... which kept nothing
    assert crvusd.balanceOf(ctl.address) == 10**24 - paid
    assert handler.calls() == 1 and vault.reports() == 1
    # the next step pays for its own interval at the rate the previous step set
    r2 = ctl.rate()
    boa.env.time_travel(seconds=600)
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == paid + r2 * 600


def test_same_block_retrigger_pays_nothing_more(env):
    ctl, crvusd, vault = env["ctl"], env["crvusd"], env["vault"]
    crvusd._mint_for_testing(ctl.address, 10**24)
    r1 = _activate(env)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    ctl.trigger()
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == r1 * 3600


def test_payment_capped_by_reserve_no_revert(env):
    ctl, crvusd, vault = env["ctl"], env["crvusd"], env["vault"]
    r1 = _activate(env)
    crvusd._mint_for_testing(ctl.address, 50 * 10**18)
    boa.env.time_travel(seconds=3600)
    assert r1 * 3600 > 50 * 10**18              # more is due than the reserve holds
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == 50 * 10**18
    assert crvusd.balanceOf(ctl.address) == 0
    boa.env.time_travel(seconds=3600)           # empty reserve: the stream has stopped
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == 50 * 10**18


def test_empty_reserve_owes_nothing_later(env):
    """Time that passed with an empty reserve is not paid for after a refill."""
    ctl, crvusd, vault = env["ctl"], env["crvusd"], env["vault"]
    _activate(env)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()                               # reserve empty: nothing paid for this hour
    assert crvusd.balanceOf(vault.address) == 0
    r2 = ctl.rate()
    crvusd._mint_for_testing(ctl.address, 10**24)
    boa.env.time_travel(seconds=600)
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == r2 * 600


def test_broken_rewards_handler_does_not_block(env):
    ctl, crvusd, vault, handler = (env[k] for k in ("ctl", "crvusd", "vault", "handler"))
    crvusd._mint_for_testing(ctl.address, 10**24)
    r1 = _activate(env)
    handler.set_broken(True)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()                               # must not revert
    assert crvusd.balanceOf(handler.address) == r1 * 3600   # waits in the handler
    assert crvusd.balanceOf(vault.address) == 0
    handler.set_broken(False)
    handler.process_rewards()                   # anyone can release it later
    assert crvusd.balanceOf(vault.address) == r1 * 3600


def test_payment_covers_at_most_max_pay_time(env):
    """A rate nobody refreshed stops paying: thirty days without a trigger are paid as one week."""
    ctl, crvusd, vault = env["ctl"], env["crvusd"], env["vault"]
    assert ctl.max_pay_time() == 7 * 86400
    crvusd._mint_for_testing(ctl.address, 10**24)
    r1 = _activate(env)
    boa.env.time_travel(seconds=30 * 86400)
    ctl.trigger()
    assert ctl.rate() >= r1                     # same pressure: the rate has not fallen
    assert crvusd.balanceOf(vault.address) == r1 * 7 * 86400


def test_interval_is_paid_at_the_smaller_of_its_two_rates(env):
    """A rate set in a spike that is gone by the next step pays nothing; a rate that has
    fallen pays the lower one; a rate that has risen pays the old one."""
    ctl, np, crvusd, vault = env["ctl"], env["np"], env["crvusd"], env["vault"]
    crvusd._mint_for_testing(ctl.address, 10**24)
    spike = _activate(env, net=6 * 10**24)      # a pressure spike sets a high rate
    np.set(0, H)                                # gone a minute later; the next trigger comes after a day
    boa.env.time_travel(seconds=86400)
    ctl.trigger()
    assert spike > 0 and ctl.rate() == 0
    assert crvusd.balanceOf(vault.address) == 0             # before: a whole day at the spike rate

    np.set(NEAR, H)                             # mild pressure: a low rate
    ctl.trigger()
    low = ctl.rate()
    np.set(6 * 10**24, H)                       # pressure rises: the next step finds a higher rate
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    high = ctl.rate()
    assert 0 < low < high
    assert crvusd.balanceOf(vault.address) == low * 3600    # paid at the old, lower rate

    np.set(NEAR, H)                             # pressure falls back: the next step finds a lower rate
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    lower = ctl.rate()
    assert 0 < lower < high
    assert crvusd.balanceOf(vault.address) == low * 3600 + lower * 3600     # paid at the new, lower rate


def test_set_max_pay_time(env):
    ctl, crvusd, vault, admin, outsider = (env[k] for k in ("ctl", "crvusd", "vault", "admin", "outsider"))
    with boa.env.prank(outsider):
        with boa.reverts():
            ctl.set_max_pay_time(0)
    crvusd._mint_for_testing(ctl.address, 10**24)
    r1 = _activate(env)
    with boa.env.prank(admin):
        ctl.set_max_pay_time(600)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == r1 * 600
    with boa.env.prank(admin):
        ctl.set_max_pay_time(0)                 # the brake: nothing is paid
    r2 = ctl.rate()
    assert r2 > 0
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == r1 * 600


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(steps=st.lists(st.tuples(st.integers(0, 10**26),          # net pressure
                                st.integers(0, 10**26),          # crvUSD in scrvUSD
                                st.integers(0, 30 * 86400),      # seconds until the next step
                                st.integers(0, 10**23)),         # crvUSD added to the reserve
                      min_size=1, max_size=8))
def test_random_runs_pay_exactly_min_of_due_and_reserve(env, steps):
    """Over random sequences: each step pays exactly min(rate * elapsed, reserve), at the
    smaller of the old and the new rate and with the elapsed time counted up to max_pay_time;
    crvUSD leaves only into scrvUSD; and the rate never exceeds the ceiling the settings imply."""
    ctl, np, vault, crvusd, handler = (env[k] for k in ("ctl", "np", "vault", "crvusd", "handler"))
    g = _gains(ctl)
    bonus_max = (g["dead_band"] - PRECISION + g["sink_cap"] * PRECISION // g["sink_per_offer"]) \
        * env["mr"].rate() // PRECISION
    with boa.env.anchor():
        np.set(0, H)
        ctl.trigger()
        added = paid_total = 0
        for net, assets, dt, topup in steps:
            rate_before = ctl.rate()
            crvusd._mint_for_testing(ctl.address, topup)
            added += topup
            np.set(net, H)
            vault.set(assets)
            boa.env.time_travel(seconds=dt)
            reserve = crvusd.balanceOf(ctl.address)
            ctl.trigger()
            paid = reserve - crvusd.balanceOf(ctl.address)
            assert paid == min(min(rate_before, ctl.rate()) * min(dt, ctl.max_pay_time()), reserve)
            paid_total += paid
            assert crvusd.balanceOf(vault.address) == paid_total
            assert crvusd.balanceOf(handler.address) == 0
            assert crvusd.balanceOf(ctl.address) == added - paid_total
            assert ctl.rate() <= bonus_max * assets // PRECISION // SECONDS_PER_YEAR
            assert 0 <= ctl.integral() <= g["max_integral"]


# =============================================================================
# Part 3 - wiring: connected or not, the fee splitter, the fee conversion
# =============================================================================

def test_not_connected_is_a_noop_but_still_forwards(kit, accts):
    e = build(kit, accts, connected=False)
    ctl, np, fd, crvusd, vault = (e[k] for k in ("ctl", "np", "fd", "crvusd", "vault"))
    lt = kit["token"].deploy("LT", "LT", 18)
    fd.set_tokens([lt.address])
    crvusd._mint_for_testing(ctl.address, 10**24)
    np.set(6 * 10**24, H)
    for _ in range(3):
        boa.env.time_travel(seconds=86400)
        ctl.trigger()
    assert ctl.rate() == 0 and not ctl.active() and ctl.integral() == 0
    assert crvusd.balanceOf(vault.address) == 0

    lt._mint_for_testing(ctl.address, 100 * 10**18)
    ctl.fill_epochs()                           # the splitter's sanity check calls this while unwired
    kept = 100 * 10**18 * FRACTION // PRECISION
    assert lt.balanceOf(fd.address) == 100 * 10**18 - kept
    assert lt.balanceOf(ctl.address) == kept    # not converted while unwired
    assert fd.filled() == 1
    assert ctl.rate() == 0 and crvusd.balanceOf(ctl.address) == 10**24
    assert ctl.kept(lt.address) == kept
    ctl.fill_epochs()                           # nothing new arrived: the kept slice is not split again
    assert lt.balanceOf(ctl.address) == kept and lt.balanceOf(fd.address) == 100 * 10**18 - kept
    lt._mint_for_testing(ctl.address, 50 * 10**18)
    ctl.fill_epochs()                           # only the new 50 are split
    kept2 = kept + 50 * 10**18 * FRACTION // PRECISION
    assert lt.balanceOf(ctl.address) == kept2 == ctl.kept(lt.address)
    assert lt.balanceOf(fd.address) == 150 * 10**18 - kept2


def test_only_a_splitter_pointing_at_us_connects(kit, accts):
    e = build(kit, accts, connected=False)
    ctl, np, factory, fd = e["ctl"], e["np"], e["factory"], e["fd"]
    np.set(6 * 10**24, H)
    factory.set_fee_receiver(fd.address)                      # a plain FeeDistributor: no fee_distributor()
    ctl.trigger()
    assert not ctl.active()
    factory.set_fee_receiver(kit["splitter"].deploy(fd.address).address)   # a splitter feeding someone else
    ctl.trigger()
    assert not ctl.active()
    factory.set_fee_receiver(boa.env.generate_address())      # not a contract at all
    ctl.trigger()
    assert not ctl.active()
    factory.set_fee_receiver(e["splitter"].address)           # ours
    ctl.trigger()
    assert ctl.active() and ctl.rate() > 0


def test_just_connected_starts_from_a_clean_slate(kit, accts):
    """The unwired period neither winds the integral nor is it paid for."""
    e = build(kit, accts, connected=False)
    ctl, np, mr, vault, crvusd, factory = (e[k] for k in ("ctl", "np", "mr", "vault", "crvusd", "factory"))
    crvusd._mint_for_testing(ctl.address, 10**24)
    np.set(3 * 10**24, H)
    for _ in range(5):
        boa.env.time_travel(seconds=7 * 86400)
        ctl.trigger()
    boa.env.time_travel(seconds=7 * 86400)
    factory.set_fee_receiver(e["splitter"].address)
    ctl.trigger()
    pressure = 3 * 10**24 * PRECISION // H
    state = dict(I=0, prevP=pressure, D=0)
    expected = _pid_reference(state, pressure, ASSETS * PRECISION // H, mr.rate(), ASSETS, 0, _gains(ctl))
    assert ctl.active() and ctl.integral() == 0 and ctl.d_pressure() == 0
    assert ctl.prev_pressure() == pressure
    assert ctl.rate() == expected > 0
    assert crvusd.balanceOf(vault.address) == 0


def test_disconnect_pays_what_accrued_then_stops(kit, accts, env):
    ctl, crvusd, vault, factory = (env[k] for k in ("ctl", "crvusd", "vault", "factory"))
    crvusd._mint_for_testing(ctl.address, 10**24)
    r1 = _activate(env)
    boa.env.time_travel(seconds=3600)
    factory.set_fee_receiver(kit["splitter"].deploy(env["fd"].address).address)   # DAO rewires the fees
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == r1 * 3600       # the hour that ran is paid
    assert ctl.rate() == 0 and not ctl.active()
    boa.env.time_travel(seconds=30 * 86400)
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == r1 * 3600       # nothing after that
    factory.set_fee_receiver(env["splitter"].address)         # wired in again: clean slate
    ctl.trigger()
    assert ctl.active() and ctl.integral() == 0
    assert crvusd.balanceOf(vault.address) == r1 * 3600


def test_sweeping_waiting_fee_shares_keeps_the_books_right(kit, accts):
    """Found on 4 Dec by review and by the random test: after the DAO swept fee shares that
    were waiting here, the record of what waits stayed as it was, and the next fee to arrive
    was taken for those shares - the lockers got none of it. Now the sweep corrects the record."""
    e = build(kit, accts, connected=False)                   # not wired in: the slice waits, unconverted
    ctl, fd, admin = e["ctl"], e["fd"], e["admin"]
    lt = kit["token"].deploy("LT", "LT", 18)
    fd.set_tokens([lt.address])
    lt._mint_for_testing(ctl.address, 170 * 10**18)
    ctl.fill_epochs()
    kept = 170 * 10**18 * FRACTION // PRECISION
    assert ctl.kept(lt.address) == kept == lt.balanceOf(ctl.address)
    with boa.env.prank(admin):
        ctl.recover(lt.address, kept, admin)                 # the DAO sweeps all of it
    assert ctl.kept(lt.address) == 0
    lt._mint_for_testing(ctl.address, kept)                  # a new fee of the same size arrives
    before = lt.balanceOf(fd.address)
    ctl.fill_epochs()
    assert lt.balanceOf(fd.address) - before == kept - kept * FRACTION // PRECISION     # shared as any other fee
    with boa.env.prank(admin):
        ctl.recover(lt.address, lt.balanceOf(ctl.address) // 3, admin)                  # a partial sweep
    assert ctl.kept(lt.address) == lt.balanceOf(ctl.address)
    other = kit["token"].deploy("X", "X", 18)                # any other token: nothing to correct
    other._mint_for_testing(ctl.address, 10**18)
    with boa.env.prank(admin):
        ctl.recover(other.address, 10**18, admin)
    assert ctl.kept(other.address) == 0 and other.balanceOf(admin) == 10**18


def test_token_set_passthrough(env):
    ctl, fd = env["ctl"], env["fd"]
    a, b = boa.env.generate_address(), boa.env.generate_address()
    fd.set_tokens([a, b])
    assert ctl.current_token_set() == fd.current_token_set() == 1
    assert ctl.token_sets(1, 0) == a
    assert ctl.token_sets(1, 1) == b
    with boa.reverts():
        ctl.token_sets(1, 2)                    # past the end: reverts, as the splitter expects


def _market(kit, e, decimals, shares_outstanding=1000 * 10**18):
    """One LT market with its cryptopool, priced so the mocks trade at fair value."""
    dec_mult = 10 ** (18 - decimals)
    p_o = 100_000 * 10**18                      # crvUSD per whole asset
    fee = 3 * 10**7                             # 0.3 % (pool fee is 1e10-scaled)
    exec_price = p_o * 999 // 1000              # the swap fills 0.1 % under the oracle
    aps = 10 ** decimals // 1000                # 1 share = 0.001 asset
    asset = kit["token"].deploy("ASSET", "ASSET", decimals)
    pool = kit["pool"].deploy(e["crvusd"].address, asset.address, p_o, fee, exec_price, dec_mult)
    lt = kit["lt"].deploy(pool.address, asset.address, aps)
    asset._mint_for_testing(lt.address, 10**6 * 10**decimals)
    e["crvusd"]._mint_for_testing(pool.address, 10**30)
    lt._mint_for_testing(boa.env.generate_address(), shares_outstanding)
    e["fd"].set_tokens([lt.address])
    return dict(lt=lt, pool=pool, asset=asset, p_o=p_o, fee=fee, exec_price=exec_price, aps=aps, dec_mult=dec_mult)


def _lt_value(m):
    """The LT's whole value in crvUSD = the half-TVL the oracle reports for it."""
    return m["lt"].totalSupply() * m["aps"] // 10**18 * m["dec_mult"] * m["p_o"] // 10**18


@pytest.mark.parametrize("decimals", [18, 8])
def test_real_fee_splitter_route(kit, accts, decimals):
    """Through the FeeSplitter as deployed: 15 % to the Merkl side, the rest to the controller,
    which passes on the lockers' share, converts its slice into the reserve and pokes the pot."""
    e = build(kit, accts, connected=False)
    ctl, np, fd, crvusd, factory, admin = (e[k] for k in ("ctl", "np", "fd", "crvusd", "factory", "admin"))
    m = _market(kit, e, decimals)
    lt, pool = m["lt"], m["pool"]
    pid = kit["pid"].deploy()
    fs = kit["fs"].deploy(fd.address, pid.address, 15 * 10**16, admin)
    with boa.env.prank(e["outsider"]):
        with boa.reverts():
            fs.set_destinations(pid.address, ctl.address)
    with boa.env.prank(admin):
        fs.set_destinations(pid.address, ctl.address)        # the DAO vote; runs ctl.fill_epochs() as its check
    assert fs.fee_distributor() == ctl.address and fd.filled() == 1
    factory.set_fee_receiver(fs.address)

    lt._mint_for_testing(fs.address, 100 * 10**18)           # fees arrive at the splitter
    np.set(3 * 10**24, _lt_value(m))
    fresh_tx()
    fs.trigger()

    to_pid = 100 * 10**18 * 15 * 10**16 // PRECISION
    to_ctl = 100 * 10**18 - to_pid
    kept = to_ctl * FRACTION // PRECISION
    assert lt.balanceOf(pid.address) == to_pid and pid.triggered() == 1
    assert lt.balanceOf(fd.address) == to_ctl - kept and fd.filled() == 2
    assert lt.balanceOf(ctl.address) == 0 and ctl.kept(lt.address) == 0   # the slice is converted
    asset_out = kept * m["aps"] // 10**18
    assert crvusd.balanceOf(ctl.address) == asset_out * m["dec_mult"] * m["exec_price"] // 10**18
    assert m["asset"].balanceOf(ctl.address) == 0
    assert ctl.active() and ctl.rate() > 0

    # both floors are the ones PID.vy computes, in the asset's own decimals
    discount = 3 * 10**18 // 2 * m["fee"] // 10**10
    total_before = lt.totalSupply() + kept                   # supply when the floor was computed
    fair = np.htvl() * kept // total_before * PRECISION // m["p_o"] // m["dec_mult"]   # half-TVL as reported at the call
    assert lt.last_min_assets() == fair * (PRECISION - discount) // PRECISION
    assert pool.last_min_dy() == asset_out * m["dec_mult"] * m["p_o"] // PRECISION * (PRECISION - discount) // PRECISION
    assert pool.last_min_dy() > asset_out * m["p_o"] // PRECISION or decimals == 18

    # a second round, a new transaction: converts again and pays for the elapsed hour
    crvusd._mint_for_testing(ctl.address, 10**24)
    r1 = ctl.rate()
    lt._mint_for_testing(fs.address, 100 * 10**18)
    np.set(3 * 10**24, _lt_value(m))
    boa.env.time_travel(seconds=3600)
    reserve = crvusd.balanceOf(ctl.address)
    fresh_tx()
    fs.trigger()
    gained = kept * m["aps"] // 10**18 * m["dec_mult"] * m["exec_price"] // 10**18
    assert crvusd.balanceOf(e["vault"].address) == r1 * 3600
    assert crvusd.balanceOf(ctl.address) == reserve + gained - r1 * 3600
    assert fd.filled() == 3


def test_fee_market_that_is_also_a_pressure_market(kit, accts):
    """The live setup: the LT whose fees are converted is also one of the pressure markets, so
    the controller reuses the oracle answer cached during the conversion."""
    e = build(kit, accts)
    ctl, np, crvusd = e["ctl"], e["np"], e["crvusd"]
    m = _market(kit, e, 8)
    with boa.env.prank(e["admin"]):
        ctl.set_pressure_lts([m["lt"].address])
    m["lt"]._mint_for_testing(ctl.address, 100 * 10**18)
    half = _lt_value(m)
    np.set(30 * half, half)                     # pressure 30, well above the sink (ASSETS / half = 9.1)
    fresh_tx()
    ctl.fill_epochs()
    assert ctl.prev_pressure() == 30 * PRECISION
    assert ctl.rate() > 0 and crvusd.balanceOf(ctl.address) > 0
    np.set(0, half)                             # next transaction: fresh answer, not the cached one
    boa.env.time_travel(seconds=3600)
    fresh_tx()
    ctl.trigger()
    assert ctl.prev_pressure() == 0 and ctl.rate() == 0


BAD_NP = """
# pragma version 0.4.3
struct PressureTvl:
    net_pressure: int256
    half_tvl: uint256
@external
@view
def net_pressure_and_tvl(lt: address, agg_price: uint256) -> PressureTvl:
    assert False, "oracle down"
    return PressureTvl(net_pressure=0, half_tvl=0)
"""

BAD_MR = """
# pragma version 0.4.3
@external
@view
def rate() -> uint256:
    assert False, "rate down"
    return 0
"""


def _wired(kit, accts):
    """The controller behind the FeeSplitter as deployed, one 8-decimals market, fees waiting."""
    e = build(kit, accts, connected=False)
    m = _market(kit, e, 8)
    pid = kit["pid"].deploy()
    fs = kit["fs"].deploy(e["fd"].address, pid.address, 15 * 10**16, e["admin"])
    with boa.env.prank(e["admin"]):
        fs.set_destinations(pid.address, e["ctl"].address)
    e["factory"].set_fee_receiver(fs.address)
    e["np"].set(30 * _lt_value(m), _lt_value(m))
    return e, m, fs, pid


def _break(name, e, m):
    """Make the controller's own step fail in one of the ways found on 4 Dec."""
    ctl = e["ctl"]
    with boa.env.prank(e["admin"]):
        if name == "empty market list":
            ctl.set_pressure_lts([])
        elif name == "pressure oracle reverts":
            ctl.set_sources(boa.loads(BAD_NP).address, e["mr"].address, e["fd"].address)
        elif name == "market-rate source reverts":
            ctl.set_sources(e["np"].address, boa.loads(BAD_MR).address, e["fd"].address)
    if name == "withdraw under its floor":
        e["np"].set(30 * _lt_value(m), 2 * _lt_value(m))     # oracle values the LT at twice what it pays out
    elif name == "half-TVL zero":
        e["np"].set(0, 0)


FAILURES = ["empty market list", "pressure oracle reverts", "market-rate source reverts",
            "withdraw under its floor", "half-TVL zero"]


@pytest.mark.parametrize("failure", FAILURES)
def test_failing_step_does_not_block_the_fee_route(kit, accts, failure):
    """Whatever stops the controller's own step, the FeeSplitter's trigger goes through: the
    Merkl side gets its 15 %, the lockers' pot gets its share and is poked. The controller's
    slice waits, is not split a second time, and is converted once the step works again."""
    e, m, fs, pid = _wired(kit, accts)
    ctl, fd, lt, crvusd = e["ctl"], e["fd"], m["lt"], e["crvusd"]
    _break(failure, e, m)
    lt._mint_for_testing(fs.address, 100 * 10**18)
    poked = fd.filled()
    fresh_tx()
    fs.trigger()                                # must not revert
    to_ctl = 100 * 10**18 - 100 * 10**18 * 15 * 10**16 // PRECISION
    kept = to_ctl * FRACTION // PRECISION
    assert lt.balanceOf(fs.address) == 0
    assert lt.balanceOf(pid.address) == 100 * 10**18 - to_ctl and pid.triggered() == 1
    assert lt.balanceOf(fd.address) == to_ctl - kept and fd.filled() == poked + 1
    assert lt.balanceOf(ctl.address) == kept == ctl.kept(lt.address)     # waits, tracked
    assert crvusd.balanceOf(ctl.address) == 0 and ctl.rate() == 0 and not ctl.active()
    with boa.reverts():
        ctl.trigger()                           # called directly, the step still says it cannot run

    lt._mint_for_testing(fs.address, 100 * 10**18)           # a second round while still broken
    fresh_tx()
    fs.trigger()
    assert lt.balanceOf(fd.address) == 2 * (to_ctl - kept) and fd.filled() == poked + 2
    assert lt.balanceOf(ctl.address) == 2 * kept == ctl.kept(lt.address)  # the first slice was not split again

    with boa.env.prank(e["admin"]):             # repaired
        ctl.set_pressure_lts([boa.env.generate_address()])
        ctl.set_sources(e["np"].address, e["mr"].address, fd.address)
    e["np"].set(30 * _lt_value(m), _lt_value(m))
    fresh_tx()
    fs.trigger()
    assert lt.balanceOf(ctl.address) == 0 and ctl.kept(lt.address) == 0
    assert crvusd.balanceOf(ctl.address) == 2 * kept * m["aps"] // 10**18 * m["dec_mult"] * m["exec_price"] // 10**18
    assert ctl.active() and ctl.rate() > 0
    assert lt.balanceOf(fd.address) == 2 * (to_ctl - kept)   # nothing more for the pot: no new fees


def test_failed_step_is_logged(kit, accts):
    e, m, fs, pid = _wired(kit, accts)
    _break("empty market list", e, m)
    m["lt"]._mint_for_testing(e["ctl"].address, 100 * 10**18)
    fresh_tx()
    e["ctl"].fill_epochs()
    assert any("StepFailed" in str(log) for log in e["ctl"].get_logs())
    assert e["ctl"].failed_steps() == 1
    with boa.env.prank(e["admin"]):
        e["ctl"].set_pressure_lts([boa.env.generate_address()])
    fresh_tx()
    e["ctl"].fill_epochs()
    assert not any("StepFailed" in str(log) for log in e["ctl"].get_logs())
    assert e["ctl"].failed_steps() == 1         # the count stays as the record


GAS_BURNER = """
# pragma version 0.4.3
struct PressureTvl:
    net_pressure: int256
    half_tvl: uint256
@external
@view
def net_pressure_and_tvl(lt: address, agg_price: uint256) -> PressureTvl:
    x: uint256 = 0
    for i: uint256 in range(1000000000):
        x += i
    return PressureTvl(net_pressure=0, half_tvl=x)
"""


def test_step_cannot_be_starved_of_gas(kit, accts):
    """Too little gas makes the whole call revert; it never lets the rest through with the
    step skipped. So a caller - or a gas estimate, which looks for the least gas that does
    not revert - cannot switch the step off."""
    e, m, fs, pid = _wired(kit, accts)
    ctl, lt = e["ctl"], m["lt"]
    lt._mint_for_testing(ctl.address, 100 * 10**18)
    assert ctl.step_gas() == 3_000_000
    seen = set()
    for gas in list(range(100_000, 3_300_001, 100_000)) + [10_000_000]:
        with boa.env.anchor():
            fresh_tx()
            try:
                ctl.fill_epochs(gas=gas)
            except Exception:
                seen.add("reverts")
                continue
            assert ctl.active() and ctl.failed_steps() == 0, f"gas {gas}: the step was skipped"
            seen.add("all done")
    assert seen == {"reverts", "all done"}
    with boa.reverts("More gas"):
        ctl.fill_epochs(gas=3_000_000)


def test_step_that_burns_all_its_gas_does_not_block(kit, accts):
    """A dependency that eats all the gas it gets: the step uses up its budget and fails; the
    fee route goes through, on about the budget and not on everything the caller brought."""
    e, m, fs, pid = _wired(kit, accts)
    ctl, fd, lt = e["ctl"], e["fd"], m["lt"]
    with boa.env.prank(e["admin"]):
        ctl.set_sources(boa.loads(GAS_BURNER).address, e["mr"].address, fd.address)
        ctl.set_step_gas(500_000)
    lt._mint_for_testing(fs.address, 100 * 10**18)
    poked = fd.filled()
    fresh_tx()
    fs.trigger(gas=20_000_000)
    assert fd.filled() == poked + 1 and ctl.failed_steps() == 1 and not ctl.active()
    assert lt.balanceOf(ctl.address) == ctl.kept(lt.address) > 0
    assert fs._computation.get_gas_used() < 2_000_000


def test_set_step_gas(env):
    ctl, admin, outsider = env["ctl"], env["admin"], env["outsider"]
    with boa.env.prank(outsider):
        with boa.reverts():
            ctl.set_step_gas(1)
    with boa.env.prank(admin):
        with boa.reverts("step_gas"):
            ctl.set_step_gas(10_000_001)        # more than MAX_STEP_GAS could ask for more than a transaction has
        ctl.set_step_gas(10_000_000)
        ctl.set_step_gas(0)                     # no budget: the step is left to trigger()
    assert ctl.step_gas() == 0
    ctl.fill_epochs()
    assert ctl.failed_steps() == 1


def test_trigger_self_is_for_the_contract_only(env):
    with boa.reverts("Not self"):
        env["ctl"].trigger_self()
    with boa.env.prank(env["admin"]):
        with boa.reverts("Not self"):
            env["ctl"].trigger_self()


def test_fee_shares_sent_straight_here_are_shared_too(kit, accts):
    """Fee shares that reach the controller outside the FeeSplitter and are converted by a
    direct trigger(): the lockers' pot gets its share of them first, as in fill_epochs()."""
    e = build(kit, accts)
    ctl, np, fd, crvusd = e["ctl"], e["np"], e["fd"], e["crvusd"]
    m = _market(kit, e, 8)
    m["lt"]._mint_for_testing(ctl.address, 100 * 10**18)
    np.set(30 * _lt_value(m), _lt_value(m))
    fresh_tx()
    ctl.trigger()
    kept = 100 * 10**18 * FRACTION // PRECISION
    assert m["lt"].balanceOf(fd.address) == 100 * 10**18 - kept
    assert m["lt"].balanceOf(ctl.address) == 0 and ctl.kept(m["lt"].address) == 0
    assert crvusd.balanceOf(ctl.address) == kept * m["aps"] // 10**18 * m["dec_mult"] * m["exec_price"] // 10**18
    assert fd.filled() == 0                     # the pot is poked by the fee route, not by a direct trigger


def test_failed_swap_is_retried_with_the_next_fee(kit, accts):
    """A swap that failed leaves the withdrawn asset here; the next fee from that market sells
    both together. (Before, and in PID.vy, it stayed until the DAO swept it.)"""
    e = build(kit, accts)
    ctl, np, crvusd = e["ctl"], e["np"], e["crvusd"]
    m = _market(kit, e, 8)
    lt, pool, asset = m["lt"], m["pool"], m["asset"]
    pool.set_broken(True)
    lt._mint_for_testing(ctl.address, 100 * 10**18)
    np.set(30 * _lt_value(m), _lt_value(m))
    fresh_tx()
    ctl.fill_epochs()
    kept = 100 * 10**18 * FRACTION // PRECISION
    stranded = kept * m["aps"] // 10**18
    assert asset.balanceOf(ctl.address) == stranded > 0 and crvusd.balanceOf(ctl.address) == 0
    pool.set_broken(False)
    ctl.trigger()                               # no new fee yet: nothing to convert, the asset still waits
    assert asset.balanceOf(ctl.address) == stranded
    lt._mint_for_testing(ctl.address, 100 * 10**18)
    np.set(30 * _lt_value(m), _lt_value(m))
    fresh_tx()
    ctl.fill_epochs()
    assert asset.balanceOf(ctl.address) == 0
    assert crvusd.balanceOf(ctl.address) == 2 * stranded * m["dec_mult"] * m["exec_price"] // 10**18
    assert pool.last_min_dy() == 2 * stranded * m["dec_mult"] * m["p_o"] // PRECISION * (PRECISION - 3 * 10**18 // 2 * m["fee"] // 10**10) // PRECISION


def test_stuck_pool_does_not_block_the_fee_pot(kit, accts):
    e = build(kit, accts)
    ctl, np, fd, crvusd = e["ctl"], e["np"], e["fd"], e["crvusd"]
    m = _market(kit, e, 8)
    m["pool"].set_broken(True)
    m["lt"]._mint_for_testing(ctl.address, 100 * 10**18)
    np.set(3 * 10**24, _lt_value(m))
    fresh_tx()
    ctl.fill_epochs()                           # must not revert
    kept = 100 * 10**18 * FRACTION // PRECISION
    assert m["lt"].balanceOf(fd.address) == 100 * 10**18 - kept and fd.filled() == 1
    assert crvusd.balanceOf(ctl.address) == 0
    assert m["asset"].balanceOf(ctl.address) == kept * m["aps"] // 10**18   # waits here, recoverable
    with boa.env.prank(e["admin"]):
        ctl.recover(m["asset"].address, kept * m["aps"] // 10**18, e["admin"])
    assert m["asset"].balanceOf(e["admin"]) == kept * m["aps"] // 10**18


def test_swap_below_floor_is_skipped(kit, accts):
    """A pool filling worse than oracle minus the discount is not traded with."""
    e = build(kit, accts)
    ctl, np, crvusd = e["ctl"], e["np"], e["crvusd"]
    m = _market(kit, e, 8)
    bad = kit["pool"].deploy(crvusd.address, m["asset"].address, m["p_o"], m["fee"], m["p_o"] * 99 // 100, m["dec_mult"])
    crvusd._mint_for_testing(bad.address, 10**30)
    lt = kit["lt"].deploy(bad.address, m["asset"].address, m["aps"])
    m["asset"]._mint_for_testing(lt.address, 10**6 * 10**8)
    lt._mint_for_testing(boa.env.generate_address(), 1000 * 10**18)
    e["fd"].set_tokens([lt.address])
    lt._mint_for_testing(ctl.address, 100 * 10**18)
    np.set(3 * 10**24, lt.totalSupply() * m["aps"] // 10**18 * m["dec_mult"] * m["p_o"] // 10**18)
    fresh_tx()
    ctl.fill_epochs()
    assert lt.withdrawals() == 1                                       # the step itself ran ...
    assert bad.swaps() == 0 and crvusd.balanceOf(ctl.address) == 0     # ... 1 % under the oracle > 0.45 % allowed


def test_dust_is_not_converted(kit, accts):
    e = build(kit, accts)
    ctl, np = e["ctl"], e["np"]
    m = _market(kit, e, 18)
    m["lt"]._mint_for_testing(ctl.address, 10**12)           # the kept slice is far under dust_floor
    np.set(3 * 10**24, _lt_value(m))
    fresh_tx()
    ctl.fill_epochs()
    assert ctl.active()                                      # the step itself ran
    assert m["lt"].withdrawals() == 0 and m["pool"].swaps() == 0


def test_split_fraction_zero_and_one(kit, accts):
    for fraction, kept in ((0, 0), (PRECISION, 100 * 10**18)):
        e = build(kit, accts, fraction=fraction)
        m = _market(kit, e, 18)
        m["lt"]._mint_for_testing(e["ctl"].address, 100 * 10**18)
        e["np"].set(3 * 10**24, _lt_value(m))
        fresh_tx()
        e["ctl"].fill_epochs()
        assert m["lt"].balanceOf(e["fd"].address) == 100 * 10**18 - kept
        assert e["crvusd"].balanceOf(e["ctl"].address) == kept * m["aps"] // 10**18 * m["exec_price"] // 10**18


# =============================================================================
# Part 4 - scrvUSD's size is read off the vault's share price
# =============================================================================

NEAR = 105 * 10**22              # net pressure just above the sink: the rate is not at its ceiling
WEEK = 7 * 86400
REWARD = ASSETS // 1000          # one reward in the mock vault: 0.1 % of the deposits, released over a week


def _close(a, b, rel=10**9):
    return abs(a - b) * rel <= max(a, b)


def _releasing(env, net=NEAR):
    """The vault is releasing a reward and the controller has taken its first reading."""
    env["vault"].reward(REWARD)
    env["np"].set(net, H)
    env["ctl"].trigger()


def _last_reading_only(env):
    """With an ema_time of one second the average is simply the last reading."""
    with boa.env.prank(env["admin"]):
        env["ctl"].set_ema_time(1)


def test_average_is_slow_by_default(env):
    assert env["ctl"].ema_time() == WEEK


def test_readings_start_with_the_first_trigger(env):
    """Deployed, the controller holds the vault's size of that moment and no share price yet:
    the first trigger only notes the price, the second one reads."""
    ctl, vault = env["ctl"], env["vault"]
    assert ctl.tvl_ema() == ASSETS and ctl.pps_last() == 0 and ctl.staked_ema_ts() == 0
    vault.reward(REWARD)
    boa.env.time_travel(seconds=86400)
    vault.set(2 * ASSETS)
    boa.env.time_travel(seconds=86400)
    env["np"].set(0, H)
    ctl.trigger()
    assert ctl.tvl_ema() == ASSETS and ctl.pps_last() == vault.pricePerShare() > 10**18
    assert ctl.staked_ema_ts() == boa.env.evm.patch.timestamp
    boa.env.time_travel(seconds=86400)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), int(ASSETS + (vault.totalAssets() - ASSETS) * 0.13312210), 10**6)


@pytest.mark.parametrize("dt", [60, 3600, 86400, 3 * 86400, 6 * 86400])
def test_reading_is_the_size_of_the_vault(env, dt):
    """Nothing but time between two triggers: what is read off the share price is the
    vault's totalAssets."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=dt)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), vault.totalAssets(), 10**6)


def test_reading_is_time_weighted(env):
    """Deposits doubled for the second half of the time between two triggers: what is read is
    the time-weighted (harmonic) mean of the two sizes, not what the vault shows at a trigger."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    a = vault.totalAssets()
    boa.env.time_travel(seconds=1800)
    vault.set(2 * a)
    boa.env.time_travel(seconds=1800)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), 4 * a // 3, 10**4)


def test_flash_deposit_does_not_move_the_step(env):
    """A deposit present only during a step leaves that step exactly as it would have been:
    same rate, same integral, same average."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    boa.env.time_travel(seconds=3600)
    with boa.env.anchor():
        ctl.trigger()
        honest = ctl.rate(), ctl.integral(), ctl.tvl_ema()
    assert honest[0] > 0 and honest[1] > 0
    a = vault.totalAssets()
    vault.set(10 * a)
    ctl.trigger()
    vault.set(a)
    assert (ctl.rate(), ctl.integral(), ctl.tvl_ema()) == honest


def test_flash_deposit_leaves_nothing_behind(env):
    """The same deposit (100x the vault) with nobody triggering after it. With the earlier way of
    reading the size it stayed recorded until the next trigger and faded into the average;
    now nothing is recorded at a trigger: a day later the average and the stream are those
    of the untouched run."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    boa.env.time_travel(seconds=3600)
    with boa.env.anchor():
        ctl.trigger()
        boa.env.time_travel(seconds=86400)
        ctl.trigger()
        honest = ctl.rate(), ctl.integral(), ctl.tvl_ema()
    a = vault.totalAssets()
    vault.set(100 * a)
    ctl.trigger()                               # the flash
    vault.set(a)
    boa.env.time_travel(seconds=86400)          # nobody triggers for a day
    ctl.trigger()
    assert (ctl.rate(), ctl.integral(), ctl.tvl_ema()) == honest
    assert ctl.rate() > 0                       # the stream is still running


def test_stepping_out_for_a_step_lowers_the_stream(env):
    """Deposits pulled for a step and put back: the gap does not move, the paid-on amount
    is the smaller live one, so the stream set at that step is lower, not higher."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    boa.env.time_travel(seconds=3600)
    with boa.env.anchor():
        ctl.trigger()
        honest, honest_i = ctl.rate(), ctl.integral()
    a = vault.totalAssets()
    vault.set(a // 2)
    ctl.trigger()
    vault.set(a)
    assert honest * 49 // 100 < ctl.rate() < honest * 51 // 100     # half the deposits out -> half the stream
    assert ctl.integral() == honest_i           # the gap, and what is gathered from it, did not move


@pytest.mark.parametrize("share,minutes", [(2, 30), (5, 30), (10, 30), (5, 120)])
def test_stepping_out_across_two_steps_no_longer_pays(env, share, minutes):
    """The earlier weak spot: out for half an hour across two triggers, then back. It raised
    the stream up to 2.3x; now the stream set while out is lower than the honest one."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    boa.env.time_travel(seconds=3600)
    with boa.env.anchor():
        ctl.trigger()
        boa.env.time_travel(seconds=minutes * 60)
        ctl.trigger()
        honest = ctl.rate()
    a = vault.totalAssets()
    vault.set(a - a // share)
    ctl.trigger()
    boa.env.time_travel(seconds=minutes * 60)
    ctl.trigger()
    vault.set(a)
    assert ctl.rate() < honest


def test_out_for_one_trigger_then_a_day_alone_changes_nothing(env):
    """What was left of the weak spot, now closed: a holder out for one trigger only, and
    nobody triggering for a day after it. The low value used to stay recorded for that day
    and tilt the average (by 0.27 %, which paid with a steep rule). Now nothing is recorded
    at a trigger: a day later the average, the integral and the stream are those of the
    untouched run."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    boa.env.time_travel(seconds=3600)
    with boa.env.anchor():
        ctl.trigger()
        boa.env.time_travel(seconds=86400)
        ctl.trigger()
        honest = ctl.rate(), ctl.integral(), ctl.tvl_ema()
    a = vault.totalAssets()
    vault.set(a * 4 // 5)                       # a fifth of the deposits out for the trigger ...
    ctl.trigger()
    vault.set(a)                                # ... and back
    boa.env.time_travel(seconds=86400)          # nobody triggers for a day
    ctl.trigger()
    for got, want in zip((ctl.rate(), ctl.integral(), ctl.tvl_ema()), honest):
        assert _close(got, want)


def test_what_the_vault_shows_at_a_trigger_is_not_recorded(env):
    """Whatever the vault shows at a trigger - 1000 times the deposits, a thousandth of them -
    the average is the one of a run in which it showed its real size every time."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    a = vault.totalAssets()
    shows = (1000 * a, a // 1000, a * 101 // 100, a * 99 // 100, a)
    with boa.env.anchor():
        for _ in shows:
            boa.env.time_travel(seconds=600)
            ctl.trigger()
        honest = ctl.tvl_ema()
    assert honest > ASSETS                      # the readings did happen
    for shown in shows:
        boa.env.time_travel(seconds=600)
        vault.set(shown)
        ema = ctl.tvl_ema()
        ctl.trigger()
        vault.set(a)
        ctl.trigger()                           # same block: nothing new to read
    assert _close(ctl.tvl_ema(), honest)


def test_real_growth_is_followed(env):
    """A real, lasting doubling is followed at the pace of the average, with no limit per
    step and nobody having to post it: 63 % of the way after one ema_time, there after many."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env, net=0)
    a = vault.totalAssets()
    vault.set(2 * a)
    for week in range(30):
        boa.env.time_travel(seconds=WEEK)
        ctl.trigger()
        if week == 0:
            assert _close(ctl.tvl_ema(), int(2 * a - (2 * a - ASSETS) * 0.36787944), 10**3)
        vault.reward(REWARD)                    # a reward a week keeps the release running
    assert _close(ctl.tvl_ema(), vault.totalAssets(), 10**3)


def test_without_a_release_the_average_stands_still(env):
    """While the vault releases nothing its share price does not move and there is nothing to
    read: the average stays where it is, whatever the vault shows, until the DAO or its
    manager posts a size - or a release is running again. (This is what a limit of zero did
    in the earlier design; that setting is gone.)"""
    ctl, np, vault, admin = env["ctl"], env["np"], env["vault"], env["admin"]
    np.set(0, H)
    assert not hasattr(ctl, "set_sample_limit") and not hasattr(ctl, "sample_limit")
    vault.set(5 * ASSETS)
    ctl.trigger()
    boa.env.time_travel(seconds=WEEK)
    ctl.trigger()
    assert ctl.tvl_ema() == ASSETS
    with boa.env.prank(admin):
        ctl.set_staked_ema(5 * ASSETS)          # posted by hand
    assert ctl.tvl_ema() == 5 * ASSETS
    vault.set(10 * ASSETS)
    vault.reward(REWARD)                        # a release is running: the size is read again
    ctl.trigger()
    boa.env.time_travel(seconds=WEEK)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), int(10 * ASSETS - 5 * ASSETS * 0.36787944), 10**3)


def test_average_of_zero_can_start(env):
    """A zero average must not be stuck at zero."""
    ctl, admin = env["ctl"], env["admin"]
    _releasing(env, net=0)
    with boa.env.prank(admin):
        ctl.set_staked_ema(0)
    boa.env.time_travel(seconds=86400)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), int(env["vault"].totalAssets() * 0.13312210), 10**4)   # 1 - exp(-1/7) of the size


@pytest.mark.parametrize("trick", ["flash", "step-out"])
def test_fed_size_cannot_be_pushed_at_all(env, trick):
    """Three days of the persistent tricks - a flash deposit, or stepping out, at a trigger
    of their own every hour - leave the average, and the stream after them, where an untouched
    run has them. (In the earlier design this held only with the limit at zero, i.e. with
    the size posted by hand.)"""
    ctl, vault, crvusd = (env[k] for k in ("ctl", "vault", "crvusd"))
    crvusd._mint_for_testing(ctl.address, 10**30)
    _releasing(env)

    def hours(n, after_each=None):
        for _ in range(n):
            boa.env.time_travel(seconds=3600)
            ctl.trigger()
            if after_each:
                after_each()
        return ctl.rate(), ctl.integral(), ctl.tvl_ema()

    def attack():
        a = vault.totalAssets()
        vault.set(10 * a if trick == "flash" else a // 2)
        ctl.trigger()
        vault.set(a)

    with boa.env.anchor():
        honest_72 = hours(72)[2]
        honest = hours(24)
    assert honest_72 > ASSETS                   # the readings did happen
    assert _close(hours(72, attack)[2], honest_72)
    for got, want in zip(hours(24), honest):
        assert _close(got, want)


def test_set_staked_ema(env):
    ctl, np, vault, admin, outsider = (env[k] for k in ("ctl", "np", "vault", "admin", "outsider"))
    np.set(NEAR, H)
    ctl.trigger()
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert ctl.integral() > 0
    with boa.env.prank(outsider):
        with boa.reverts():
            ctl.set_staked_ema(1)
    with boa.env.prank(admin):
        ctl.set_staked_ema(3 * ASSETS)
    assert ctl.tvl_ema() == 3 * ASSETS
    assert ctl.integral() == 0                  # gathered against the old average: dropped
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert ctl.tvl_ema() == 3 * ASSETS          # the vault releases nothing: the posted size holds
    vault.reward(REWARD)
    boa.env.time_travel(seconds=3600)
    with boa.env.prank(admin):
        ctl.set_staked_ema(3 * ASSETS)          # the readings restart at the moment of posting ...
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    weight = 1 - 2.718281828 ** (-3600 / WEEK)  # ... so the hour before it is not read into the posted size
    assert _close(ctl.tvl_ema(), int(3 * ASSETS - (3 * ASSETS - vault.totalAssets()) * weight), 10**6)


# --- the reading, case by case -------------------------------------------------

def test_reward_added_between_two_readings_is_counted_exactly_if_it_slows_the_release(env):
    """A reward added between two readings changes the vault's release at a moment the
    controller did not see. If the release is slower after it, the old one is counted up to
    the addition and the new one from there: exact (the two sizes, each weighted with the
    shares released while it lasted)."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=6 * 86400 - 43200)
    ctl.trigger()
    r0, size0 = vault.profitUnlockingRate(), vault.totalAssets()
    boa.env.time_travel(seconds=43200)
    vault.reward(REWARD // 2)                   # late in the old release: the merged one runs slower
    r1, size1 = vault.profitUnlockingRate(), vault.totalAssets()
    assert r1 < r0
    boa.env.time_travel(seconds=43200)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), (r0 + r1) * size0 * size1 // (r0 * size1 + r1 * size0), 10**6)


def test_reward_added_between_two_readings_is_counted_exactly_if_it_speeds_the_release(env):
    """One addition that speeds the release up (11x here, added halfway): counted exactly as
    well - to the second the vault rounds its release times to. (Before the ceiling on what
    was released before the last addition, the faster release was counted for the whole time
    and the vault read 1.83x too large.)"""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    r0, size0 = vault.profitUnlockingRate(), vault.totalAssets()
    boa.env.time_travel(seconds=1800)
    vault.reward(10 * REWARD)
    r1, size1 = vault.profitUnlockingRate(), vault.totalAssets()
    assert r1 > 10 * r0
    boa.env.time_travel(seconds=1800)
    ctl.trigger()
    exact = (r0 + r1) * size0 * size1 // (r0 * size1 + r1 * size0)
    assert exact <= ctl.tvl_ema() and _close(ctl.tvl_ema(), exact, 10**3)


def test_reward_after_a_dry_spell_is_read_from_the_addition_on(env):
    """Closed (found 4 Dec 2026): the vault has released nothing for a while, then a reward is
    added between two triggers. The new release used to be counted for the whole time since
    the last reading (a reward an hour before a daily trigger read the vault 24x too large).
    A release that started from nothing is as old as the time since that addition, which
    shows in its end date: it is counted from the addition on."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=8 * 86400)      # the release ran out a day ago
    ctl.trigger()
    boa.env.time_travel(seconds=23 * 3600)
    vault.set(3 * vault.totalAssets())
    vault.reward(REWARD)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), vault.totalAssets())


def test_dust_before_a_reward_after_a_dry_spell_does_not_inflate_the_reading(env):
    """The same with a dust addition right after the reading, which makes the later reward
    merge into a running release instead of starting a fresh one. The dust release itself
    counts for nothing, but the vault rounds the merged release's time to whole seconds, so
    it looks up to a second older than it is: about one second of release too much, here
    against the 3,600 since the reward (0.03 % too large)."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=8 * 86400)
    ctl.trigger()
    boa.env.time_travel(seconds=12)
    vault.reward(10**12)
    boa.env.time_travel(seconds=23 * 3600)
    vault.reward(REWARD)
    assert vault.fullProfitUnlockDate() - vault.lastProfitUpdate() < WEEK      # merged, not fresh
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert vault.totalAssets() <= ctl.tvl_ema() and _close(ctl.tvl_ema(), vault.totalAssets(), 1500)


def test_two_rewards_shortly_before_a_trigger_after_a_dry_spell(env):
    """What is left of it, pinned: nothing released at the last reading, then TWO additions
    before the next one. What the first released before the second is counted with the
    ceiling, which is too high by up to (unlock time) / (unlock time - time since the last
    reading): 1.17x after a day, 2x after 3.5 days. Here: a day, the two half an hour apart."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=8 * 86400)
    ctl.trigger()
    boa.env.time_travel(seconds=23 * 3600)
    vault.reward(REWARD)
    boa.env.time_travel(seconds=1800)
    vault.reward(10**12)
    boa.env.time_travel(seconds=1800)
    ctl.trigger()
    assert 1070 <= ctl.tvl_ema() * 1000 // vault.totalAssets() <= 1090


def test_hidden_speed_up_then_dust_is_not_read_too_small(env):
    """A reward right after a reading speeds the release up; a dust addition right before the
    next reading moves the vault's last-addition time there. Counting the old release up to
    the last addition would miss the faster release in between (vault read at 1/1.8 here);
    the present release counted all along does not."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=3 * 86400)
    ctl.trigger()
    r0 = vault.profitUnlockingRate()
    vault.reward(REWARD)
    assert vault.profitUnlockingRate() > r0 * 17 // 10
    boa.env.time_travel(seconds=86400 - 600)
    vault.reward(10**12)
    boa.env.time_travel(seconds=600)
    ctl.trigger()
    assert vault.totalAssets() <= ctl.tvl_ema() and _close(ctl.tvl_ema(), vault.totalAssets(), 10**4)


def test_release_that_ended_between_two_readings(env):
    """The release ends between two readings: only what was released up to its end is
    counted. After the end there is nothing to read, and the average holds."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=6 * 86400)
    ctl.trigger()
    vault.set(3 * vault.totalAssets())
    boa.env.time_travel(seconds=2 * 86400)      # the release ends after one of these two days
    ctl.trigger()
    assert _close(ctl.tvl_ema(), vault.totalAssets(), 10**6)
    ema = ctl.tvl_ema()
    vault.set(ASSETS)
    boa.env.time_travel(seconds=86400)
    ctl.trigger()
    assert ctl.tvl_ema() == ema


@pytest.mark.parametrize("reward,read", [(10**3, False), (3 * 10**12, False), (3 * 10**13, True)])
def test_growth_too_small_is_not_read(env, reward, read):
    """A release too small to move the share price by a millionth of a millionth between
    two readings is not read from (the reading would be all rounding)."""
    ctl, np, vault = env["ctl"], env["np"], env["vault"]
    np.set(0, H)
    vault.reward(reward)
    ctl.trigger()
    _last_reading_only(env)
    vault.set(3 * ASSETS)
    boa.env.time_travel(seconds=86400)
    ctl.trigger()
    if read:
        assert _close(ctl.tvl_ema(), 3 * ASSETS, 10**5)
    else:
        assert ctl.tvl_ema() == ASSETS


def test_payment_of_its_own_is_taken_into_the_next_reading(env):
    """The controller's own payment adds a reward to the vault and so changes its release.
    That is noted in the same call, so the next reading counts it exactly."""
    ctl, vault, crvusd = env["ctl"], env["vault"], env["crvusd"]
    vault.follow(crvusd.address)                # this vault takes the payments in as rewards
    crvusd._mint_for_testing(ctl.address, 10**24)
    _releasing(env, net=6 * 10**24)
    _last_reading_only(env)
    for _ in range(3):
        boa.env.time_travel(seconds=3600)
        size, rate_before = vault.totalAssets(), vault.profitUnlockingRate()
        ctl.trigger()
        assert vault.totalAssets() > size and vault.profitUnlockingRate() > rate_before    # paid, release changed
        assert ctl.unlock_rate_last() == vault.profitUnlockingRate()
        assert ctl.unlock_end_last() == vault.fullProfitUnlockDate()
        assert _close(ctl.tvl_ema(), size, 10**6)                                          # read before paying


def _locked(vault):
    """crvUSD worth of the rewards the mock vault has not released yet."""
    left = max(vault.fullProfitUnlockDate() - boa.env.evm.patch.timestamp, 0)
    return vault.profitUnlockingRate() * left // 10**12 * vault.pricePerShare() // 10**18


def test_release_that_ran_out_before_an_addition_is_not_read(env):
    """Closed, was the widest gap: the release known from the last reading runs out, and a
    reward is added after that, all before the next reading. Another addition may then have
    hitched onto the old release's last hours, run and ended unseen in between (here: 16 % of
    what was still locked, hidden by a dust addition a day later - that read the vault 14 %
    too small, and up to 50 % with other timings). Such a stretch is not read at all."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=WEEK - 4320)    # 0.05 days before the release ends
    ctl.trigger()
    ema = ctl.tvl_ema()
    with boa.env.anchor():                      # the attack
        vault.reward(_locked(vault) * 158 // 1000)
        boa.env.time_travel(seconds=86400)
        vault.reward(10)
        ctl.trigger()
        assert ctl.tvl_ema() == ema
    with boa.env.anchor():                      # seen in between by anyone's trigger: read, and not too small
        vault.reward(_locked(vault) * 158 // 1000)
        boa.env.time_travel(seconds=43200)
        ctl.trigger()
        assert ctl.tvl_ema() >= vault.totalAssets()
        boa.env.time_travel(seconds=43200)
        vault.reward(10)
        ctl.trigger()
        assert _close(ctl.tvl_ema(), vault.totalAssets(), 10**5)
    boa.env.time_travel(seconds=86400)          # no attack at all: the release ran out, then a new reward
    vault.set(2 * vault.totalAssets())
    vault.reward(REWARD)
    ctl.trigger()
    assert ctl.tvl_ema() == ema                 # that stretch is not read either ...
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), vault.totalAssets(), 10**6)    # ... the next one is


def test_vault_that_shows_no_release_is_not_read(env):
    """Closed, was the worst case: an addition of dust one block after a reading, the release
    runs out, and a 1-wei addition (too small to lock a share) makes the vault forget its
    release: it then shows none at all, and what ran since the last reading cannot be told
    (this read the vault at next to nothing). Not read."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=WEEK - 4320)
    ctl.trigger()
    ema = ctl.tvl_ema()
    boa.env.time_travel(seconds=12)
    vault.reward(10**6)
    boa.env.time_travel(seconds=86400)
    vault.reward(1)
    assert vault.fullProfitUnlockDate() == 0 and vault.lastProfitUpdate() > ctl.staked_ema_ts()
    ctl.trigger()
    assert ctl.tvl_ema() == ema


@pytest.mark.parametrize("left,days,first,second,low,high", [(3.703, 1, 0.0827, 0.208, 980, 995), (4.109, 4, 0.958, 0.627, 670, 720)])
def test_two_reward_additions_between_two_readings_can_read_too_small(env, left, days, first, second, low, high):
    """The known gap, pinned at the worst cases a random search found (see the report): with
    TWO additions between two readings, one right after the first reading that speeds the
    release up and one right before the second that slows it down again, the faster release
    in between is not visible afterwards. A slow-down is only possible once less than half
    the release time is left, so the gap is small when triggers are not far apart: read
    1.4 % too small with a day between two readings, 31 % with four days."""
    ctl, vault = env["ctl"], env["vault"]
    _releasing(env)
    _last_reading_only(env)
    boa.env.time_travel(seconds=WEEK - int(left * 86400))
    ctl.trigger()
    r0 = vault.profitUnlockingRate()
    vault.reward(int(_locked(vault) * first))
    assert vault.profitUnlockingRate() > r0
    boa.env.time_travel(seconds=days * 86400)
    r1 = vault.profitUnlockingRate()
    vault.reward(int(_locked(vault) * second))
    assert vault.profitUnlockingRate() < r1
    ctl.trigger()
    assert low <= ctl.tvl_ema() * 1000 // vault.totalAssets() <= high


def test_set_scrvusd_restarts_the_readings(kit, env):
    """Pointed at another vault, the controller does not read the size across the two share
    prices; it starts reading the new vault from that moment."""
    ctl, crvusd, admin = env["ctl"], env["crvusd"], env["admin"]
    _releasing(env, net=0)
    vault2 = kit["vault"].deploy(4 * ASSETS)
    vault2.reward(40 * REWARD)
    boa.env.time_travel(seconds=3 * 86400)      # the new vault's share price is already higher
    handler2 = kit["handler"].deploy(crvusd.address, vault2.address)
    ctl.trigger()
    ema = ctl.tvl_ema()
    boa.env.time_travel(seconds=3600)
    with boa.env.prank(admin):
        ctl.set_scrvusd(vault2.address, handler2.address)
    assert ctl.tvl_ema() == ema
    assert ctl.pps_last() == vault2.pricePerShare() > 10**18
    assert ctl.unlock_rate_last() == vault2.profitUnlockingRate()
    _last_reading_only(env)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert _close(ctl.tvl_ema(), vault2.totalAssets(), 10**6)


def test_preview_signals(env):
    ctl, np, vault = env["ctl"], env["np"], env["vault"]
    np.set(3 * 10**24, H)
    s = ctl.preview_signals()
    assert s[0] == 3 * 10**24 * PRECISION // H
    assert s[1] == ASSETS * PRECISION // H
    np.set(-10**24, H)                          # negative net pressure counts as none
    assert ctl.preview_signals()[0] == 0
    np.set(0, 0)
    with boa.reverts("No pools"):
        ctl.preview_signals()


# =============================================================================
# Part 5 - who may do what
# =============================================================================

def test_only_owner_changes_settings(env):
    ctl, admin, outsider = env["ctl"], env["admin"], env["outsider"]
    calls = [
        lambda: ctl.set_gains(*YB_GAINS),
        lambda: ctl.set_pressure_lts([boa.env.generate_address()]),
        lambda: ctl.set_split_fraction(PRECISION // 10),
        lambda: ctl.set_ema_time(1000),
        lambda: ctl.set_staked_ema(ASSETS),
        lambda: ctl.set_max_pay_time(3600),
        lambda: ctl.set_step_gas(2_500_000),
        lambda: ctl.set_scrvusd(env["vault"].address, env["handler"].address),
        lambda: ctl.set_manager(outsider),
        lambda: ctl.set_sources(env["np"].address, env["mr"].address, env["fd"].address),
        lambda: ctl.set_execution_params(10**18, 10**12),
        lambda: ctl.recover(env["crvusd"].address, 0, outsider),
        lambda: ctl.transfer_ownership(outsider),
    ]
    for call in calls:
        with boa.env.prank(outsider):
            with boa.reverts():
                call()
    with boa.env.prank(admin):
        for call in calls[:-2]:                 # all but handing a role to the outsider
            call()
        with boa.reverts("fraction > 1"):
            ctl.set_split_fraction(PRECISION + 1)
        ctl.set_split_fraction(PRECISION)
    assert ctl.split_fraction() == PRECISION and ctl.owner() == admin


def test_manager_role(env):
    """As in the live Merkl controller: the manager may tune and brake, nothing else."""
    ctl, crvusd, admin, outsider = (env[k] for k in ("ctl", "crvusd", "admin", "outsider"))
    mgr = boa.env.generate_address()
    assert ctl.manager() == "0x0000000000000000000000000000000000000000"
    with boa.env.prank(outsider):
        with boa.reverts():
            ctl.set_manager(mgr)
    with boa.env.prank(mgr):
        with boa.reverts("Not manager"):
            ctl.set_max_pay_time(0)             # not the manager yet
    with boa.env.prank(admin):
        ctl.set_manager(mgr)
    assert ctl.manager() == mgr
    may = [lambda: ctl.set_gains(*YB_GAINS), lambda: ctl.set_execution_params(10**18, 10**12),
           lambda: ctl.set_max_pay_time(0), lambda: ctl.set_staked_ema(ASSETS), lambda: ctl.set_step_gas(2_000_000)]
    may_not = [lambda: ctl.recover(crvusd.address, 0, mgr), lambda: ctl.set_sources(env["np"].address, env["mr"].address, env["fd"].address),
               lambda: ctl.set_pressure_lts([mgr]), lambda: ctl.set_split_fraction(0), lambda: ctl.set_ema_time(1),
               lambda: ctl.set_scrvusd(env["vault"].address, env["handler"].address), lambda: ctl.set_manager(mgr),
               lambda: ctl.transfer_ownership(mgr)]
    with boa.env.prank(mgr):
        for call in may:
            call()
        for call in may_not:
            with boa.reverts():
                call()
    with boa.env.prank(admin):
        ctl.set_manager("0x0000000000000000000000000000000000000000")      # role switched off
    with boa.env.prank(mgr):
        for call in may:
            with boa.reverts("Not manager"):
                call()


def test_manager_can_brake_at_once(env):
    ctl, crvusd, vault, admin = (env[k] for k in ("ctl", "crvusd", "vault", "admin"))
    mgr = boa.env.generate_address()
    with boa.env.prank(admin):
        ctl.set_manager(mgr)
    crvusd._mint_for_testing(ctl.address, 10**24)
    assert _activate(env) > 0
    with boa.env.prank(mgr):
        ctl.set_max_pay_time(0)
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert crvusd.balanceOf(vault.address) == 0 and crvusd.balanceOf(ctl.address) == 10**24


def test_set_scrvusd(kit, env):
    """The DAO can point the controller at another vault and RewardsHandler."""
    ctl, np, crvusd, admin = (env[k] for k in ("ctl", "np", "crvusd", "admin"))
    vault2 = kit["vault"].deploy(4 * ASSETS)
    handler2 = kit["handler"].deploy(crvusd.address, vault2.address)
    crvusd._mint_for_testing(ctl.address, 10**24)
    r1 = _activate(env, net=20 * 10**24)
    with boa.env.prank(admin):
        ctl.set_scrvusd(vault2.address, handler2.address)
        ctl.set_staked_ema(4 * ASSETS)
    assert ctl.vault() == vault2.address and ctl.rewards_handler() == handler2.address
    boa.env.time_travel(seconds=3600)
    ctl.trigger()
    assert crvusd.balanceOf(vault2.address) == r1 * 3600 and crvusd.balanceOf(env["vault"].address) == 0
    assert ctl.preview_signals()[1] == 4 * ASSETS * PRECISION // H


def test_anyone_may_trigger_but_gets_nothing(env):
    ctl, crvusd, outsider = env["ctl"], env["crvusd"], env["outsider"]
    crvusd._mint_for_testing(ctl.address, 10**24)
    _activate(env)
    boa.env.time_travel(seconds=3600)
    with boa.env.prank(outsider):
        ctl.trigger()
        ctl.fill_epochs()
    assert crvusd.balanceOf(outsider) == 0


def test_recover(env):
    ctl, crvusd, admin, outsider = (env[k] for k in ("ctl", "crvusd", "admin", "outsider"))
    crvusd._mint_for_testing(ctl.address, 10**20)
    with boa.env.prank(outsider):
        with boa.reverts():
            ctl.recover(crvusd.address, 10**20, outsider)
    with boa.env.prank(admin):
        ctl.recover(crvusd.address, 10**20, admin)
    assert crvusd.balanceOf(admin) == 10**20


def test_constructor_rejects_fraction_above_one(kit, accts):
    with boa.reverts("fraction > 1"):
        build(kit, accts, fraction=PRECISION + 1)
