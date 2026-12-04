"""
Stateful test: random sequences of everything that can happen to the controller - fees
arriving, the FeeSplitter (as deployed) being triggered, direct triggers, time passing,
pressure and scrvUSD's size moving, rewards added to scrvUSD, top-ups, the oracle /
RewardsHandler / pools breaking and recovering, the DAO rewiring and changing settings - with
the rules below checked after every single step. The vault mock releases rewards the way
Yearn V3 does, and takes the controller's own payments in as rewards. Same tool Yield Basis uses for its gauge (hypothesis RuleBasedStateMachine).

Rules checked:
  R1  the fee route never fails: FeeSplitter.trigger() and fill_epochs() always go through
  R2  the lockers' pot gets exactly its share of every fee, once
  R3  the controller's slice is taken once; what waits is tracked (kept <= balance)
  R4  crvUSD leaves the controller only into scrvUSD (RewardsHandler -> vault)
  R5  a step pays exactly min(rate * min(elapsed, max_pay_time), reserve), rate = the smaller of old and new
  R6  a step never sets a rate above the ceiling its settings imply; no rate while not wired in
  R7  after every step while wired in, the integral is within [0, max_integral] (while not wired
      in the stored integral is not used and not touched; the first step after re-wiring
      starts from 0)
  R8  the size average never falls below the smallest size the vault really had (or the DAO
      posted): the vault is read larger at times, never smaller. Checked as long as no two
      reward additions at different moments fell between two readings (the known gap, see
      test_two_reward_additions_between_two_readings_can_read_too_small) and the vault has
      not been emptied of (nearly) all its holders.
  R9  a step fails inside the fee route only for a reason present at that moment
  R10 a direct trigger() fails only when the step cannot run
"""
import boa
from hypothesis import HealthCheck, settings
import hypothesis.strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule, invariant, run_state_machine_as_test

from test_scrvusd_controller import kit, build, _market, fresh_tx, PRECISION, FRACTION, H, ASSETS, YB_GAINS   # noqa: F401


SECONDS_PER_YEAR = 365 * 86400
DT = st.one_of(st.just(0), st.integers(1, 3600), st.integers(0, 3 * 86400), st.integers(0, 60 * 86400))
RARELY = st.sampled_from([False, False, False, True])        # things break now and then, not half the time
ZERO_GAINS = (0, 0, 0, 0, 0, 0, 10**18, 10**18, 6 * 3600)
STEEP = (116 * 10**16, 50 * 10**18, 1988 * 10**18, 0, 293 * 10**16, 22 * 10**18, 16 * 10**17, 5 * 10**17, 6 * 3600)

# Net-pressure oracle with one half-TVL per LT (the withdraw floor needs each market's own) and a switch to fail.
NP2 = """
# pragma version 0.4.3
struct PressureTvl:
    net_pressure: int256
    half_tvl: uint256
net: public(HashMap[address, int256])
htvl: public(HashMap[address, uint256])
broken: public(bool)
@external
def set(lt: address, n: int256, t: uint256):
    self.net[lt] = n
    self.htvl[lt] = t
@external
def set_broken(b: bool):
    self.broken = b
@external
@view
def net_pressure_and_tvl(lt: address, agg_price: uint256) -> PressureTvl:
    assert not self.broken, "oracle down"
    return PressureTvl(net_pressure=self.net[lt], half_tvl=self.htvl[lt])
"""


STATS = dict(calls=0, steps_ran=0, steps_failed=0, direct_refused=0, payments=0, capped_by_reserve=0, capped_by_time=0,
             conversions=0, rate_positive=0, lockers_got_shares=0, unwired_calls=0,
             readings=0, readings_larger=0, r8_checks=0, runs=0, runs_with_the_gap=0, runs_with_dust=0, rewired_steps=0)


class Controller(RuleBasedStateMachine):
    KIT = None
    ACCTS = None

    def __init__(self):
        super().__init__()
        self._anchor = boa.env.anchor()
        self._anchor.__enter__()
        kit, accts = self.KIT, self.ACCTS
        e = build(kit, accts, connected=False)
        self.e, self.ctl, self.crvusd, self.vault, self.handler, self.fd = e, e["ctl"], e["crvusd"], e["vault"], e["handler"], e["fd"]
        self.admin, self.outsider, self.factory = e["admin"], e["outsider"], e["factory"]
        self.np = boa.loads(NP2)
        self.plt = boa.env.generate_address()                 # the pressure market
        self.np.set(self.plt, 3 * 10**24, H)                  # pressure 6 against a sink of 2: the stream runs
        self.m = [_market(kit, e, 8), _market(kit, e, 18)]
        self.lts = [m["lt"] for m in self.m]
        self.fd.set_tokens([lt.address for lt in self.lts])
        self.pid = kit["pid"].deploy()
        self.fs = kit["fs"].deploy(self.fd.address, self.pid.address, 15 * 10**16, self.admin)
        self.elsewhere = kit["splitter"].deploy(self.fd.address)
        with boa.env.prank(self.admin):
            self.ctl.set_sources(self.np.address, e["mr"].address, self.fd.address)
            self.ctl.set_pressure_lts([self.plt])
            self.fs.set_destinations(self.pid.address, self.ctl.address)
        self.factory.set_fee_receiver(self.fs.address)
        self.crvusd._mint_for_testing(self.ctl.address, 10**22)
        self.wired, self.oracle_down, self.gains = True, False, YB_GAINS
        self.fd_expected = [lt.balanceOf(self.fd.address) for lt in self.lts]
        self.waiting = [0, 0]                                 # fee shares already split, waiting to be converted
        self.vault.follow(self.crvusd.address)                # the controller's payments are rewards in the vault
        self.vault.reward(ASSETS // 1000)                     # scrvUSD is releasing rewards from the start
        self.sizes = [ASSETS, self.vault.totalAssets()]
        self.additions = set()                                # moments rewards were added since the last reading
        self.r8 = True
        STATS["runs"] += 1
        self.fd_poked = self.fd.filled()

    def teardown(self):
        self._anchor.__exit__(None, None, None)

    # --- helpers -------------------------------------------------------------

    def _oracle_tracks_markets(self):
        """A real oracle follows each market; keep the mock's half-TVL at each LT's fair value."""
        for m in self.m:
            lt = m["lt"]
            self.np.set(lt.address, 0, lt.totalSupply() * m["aps"] // 10**18 * m["dec_mult"] * m["p_o"] // 10**18)

    def _pools_crvusd(self):
        return sum(self.crvusd.balanceOf(m["pool"].address) for m in self.m)

    def _paid_out(self):
        return self.crvusd.balanceOf(self.vault.address) + self.crvusd.balanceOf(self.handler.address)

    def _step_can_run(self):
        return not (self.wired and self.oracle_down)

    def _added(self):
        """Rewards were (or may have been) added to the vault now."""
        self.additions.add(boa.env.evm.patch.timestamp)
        self.sizes.append(self.vault.totalAssets())

    def _read(self, ema_before=None):
        """The controller took a reading now."""
        seen = {t for t in self.additions if t > self.read_ts} if hasattr(self, "read_ts") else self.additions
        if len(seen) >= 2 and self.r8:
            self.r8 = False
            STATS["runs_with_the_gap"] += 1
        self.additions = set()
        self.read_ts = boa.env.evm.patch.timestamp
        if ema_before is not None and self.ctl.tvl_ema() != ema_before:
            STATS["readings"] += 1
            STATS["readings_larger"] += self.ctl.tvl_ema() > max(self.sizes[-1], ema_before) * (10**6 + 1) // 10**6

    def _run(self, call, through_fee_route, arrivals=(0, 0)):
        """Run one triggering call and check R1-R5, R9, R10 around it."""
        ctl = self.ctl
        self._oracle_tracks_markets()
        fraction = ctl.split_fraction()
        rate0, last0, mpt, active0 = ctl.rate(), ctl.last_ts(), ctl.max_pay_time(), ctl.active()
        bal0, paid0, pools0, failed0, poked0 = self.crvusd.balanceOf(ctl.address), self._paid_out(), self._pools_crvusd(), ctl.failed_steps(), self.fd.filled()
        withdrawals0 = [lt.withdrawals() for lt in self.lts]
        model0 = (list(self.fd_expected), list(self.waiting))
        ema0, reports0 = ctl.tvl_ema(), self.vault.reports()
        for i, lt in enumerate(self.lts):       # R2 model: the share of what arrives, taken once (direct triggers share too)
            after_arrival = lt.balanceOf(ctl.address) + arrivals[i]
            arrived = after_arrival - min(self.waiting[i], after_arrival)
            rest = arrived - arrived * fraction // PRECISION
            self.fd_expected[i] += rest
            if arrived > 0:
                self.waiting[i] = after_arrival - rest
        fresh_tx()
        try:
            call()
            failed = None
        except Exception as ex:
            failed = str(ex).split("\n")[0][:80]
        now = boa.env.evm.patch.timestamp
        if through_fee_route:
            assert failed is None, f"R1: the fee route failed: {failed}"
            assert self.fd.filled() == poked0 + 1, "R1: the fee pot was not poked exactly once"
            step_failed = ctl.failed_steps() - failed0
            budget_ok = ctl.step_gas() > 0
            assert step_failed == (0 if (self._step_can_run() and budget_ok) else 1), \
                f"R9: step failed {step_failed}x; wired {self.wired}, oracle down {self.oracle_down}, step gas {ctl.step_gas()}"
            ran = step_failed == 0
        else:
            assert (failed is None) == self._step_can_run(), f"R10: direct trigger: {failed}; wired {self.wired}, oracle down {self.oracle_down}"
            assert ctl.failed_steps() == failed0 and self.fd.filled() == poked0
            ran = failed is None
            if not ran:                         # reverted as a whole: nothing was forwarded either
                self.fd_expected, self.waiting = model0
        for i, lt in enumerate(self.lts):
            assert lt.balanceOf(self.fd.address) == self.fd_expected[i], f"R2: lockers' share of LT {i}"
        for i, lt in enumerate(self.lts):       # a conversion withdraws every share held: nothing waits after it
            if lt.withdrawals() > withdrawals0[i]:
                self.waiting[i] = 0
            assert ctl.kept(lt.address) == self.waiting[i], f"R3: kept {ctl.kept(lt.address)} but {self.waiting[i]} is waiting (LT {i})"
        gained = pools0 - self._pools_crvusd()
        paid = self._paid_out() - paid0
        if ran:
            self._read(ema0)                    # every step that ran starts with a reading ...
            if self.vault.reports() > reports0:
                self._added()                   # ... and its payment is a reward addition of its own, at this moment
        STATS["calls"] += 1
        STATS["steps_ran" if ran else ("steps_failed" if through_fee_route else "direct_refused")] += 1
        STATS["payments"] += paid > 0
        STATS["conversions"] += gained > 0
        STATS["rate_positive"] += ctl.rate() > 0
        STATS["unwired_calls"] += not self.wired
        STATS["lockers_got_shares"] += through_fee_route and any(a > 0 for a in arrivals)
        if ran and paid > 0:
            STATS["capped_by_reserve"] += paid < (min(rate0, ctl.rate()) if self.wired else rate0) * min(now - last0, mpt)
            STATS["capped_by_time"] += now - last0 > mpt
        assert self.crvusd.balanceOf(ctl.address) == bal0 + gained - paid, "R4: crvUSD moved somewhere else"
        if ran:
            # R5: at the smaller of the old rate and the one this step set (the old one when the DAO just unwired it)
            due = (min(rate0, ctl.rate()) if self.wired else rate0) * min(now - last0, mpt)
            assert paid == min(due, bal0 + gained), f"R5: paid {paid}, due {due}, reserve {bal0 + gained}"
            assert ctl.last_ts() == now
            if self.wired:
                # R7, checked after a step: lowering max_integral by set_gains only takes effect at the next step
                assert 0 <= ctl.integral() <= ctl.max_integral(), "R7: integral out of range after a step"
                if not active0:
                    assert ctl.integral() == 0, "R7: the first step after re-wiring did not start from 0"
                    STATS["rewired_steps"] += 1
                assert ctl.active()
                g = self.gains                  # R6: the ceiling of the gains in force at this step
                bonus_max = (max(g[6] - PRECISION, 0) + g[5] * PRECISION // g[7]) * self.e["mr"].rate() // PRECISION
                assert ctl.rate() <= bonus_max * min(ctl.tvl_ema(), self.vault.totalAssets()) // PRECISION // SECONDS_PER_YEAR, "R6: rate above its ceiling"
                for lt in self.lts:             # R3: nothing above dust waits after a step that ran
                    assert lt.balanceOf(ctl.address) < ctl.dust_floor() or ctl.kept(lt.address) == 0
            else:
                assert not ctl.active() and ctl.rate() == 0, "R6: a rate while not wired in"
        else:
            assert paid == 0 and gained == 0 and ctl.rate() == rate0 and ctl.last_ts() == last0 and ctl.active() == active0, \
                "a failed step left a trace"

    # --- what can happen -----------------------------------------------------

    @rule(i=st.integers(0, 1), amount=st.one_of(st.integers(10**18, 500 * 10**18), st.integers(10**18, 500 * 10**18), st.integers(0, 10**12)), dt=DT)
    def fees_arrive_and_splitter_is_triggered(self, i, amount, dt):
        boa.env.time_travel(seconds=dt)
        lt = self.lts[i]
        lt._mint_for_testing(self.fs.address, amount)
        to_ctl = [0, 0]
        to_ctl[i] = amount - amount * 15 * 10**16 // PRECISION
        self._run(self.fs.trigger, True, to_ctl)
        assert lt.balanceOf(self.fs.address) == 0

    @rule(dt=DT)
    def splitter_is_triggered(self, dt):
        boa.env.time_travel(seconds=dt)
        self._run(self.fs.trigger, True)

    @rule(dt=DT)
    def fill_epochs_is_called(self, dt):
        boa.env.time_travel(seconds=dt)
        self._run(self.ctl.fill_epochs, True)

    @rule(dt=DT)
    def anyone_triggers(self, dt):
        boa.env.time_travel(seconds=dt)
        with boa.env.prank(self.outsider):
            self._run(self.ctl.trigger, False)

    @rule(dt=DT)
    def anyone_triggers_while_the_oracle_is_down(self, dt):
        boa.env.time_travel(seconds=dt)
        was = self.oracle_down
        self.np.set_broken(True)
        self.oracle_down = True
        with boa.env.prank(self.outsider):
            self._run(self.ctl.trigger, False)  # R10: refused if wired in, and nothing forwarded either
        self.np.set_broken(was)
        self.oracle_down = was

    @rule(i=st.integers(0, 1), amount=st.integers(0, 50 * 10**18))
    def fee_shares_are_sent_straight_to_the_controller(self, i, amount):
        self.lts[i]._mint_for_testing(self.ctl.address, amount)

    @rule(dt=st.one_of(st.integers(0, 3600), st.integers(0, 3 * 86400), st.integers(0, 60 * 86400)))
    def time_passes(self, dt):
        boa.env.time_travel(seconds=dt)

    @rule(net=st.one_of(st.integers(-10**24, 10**25), st.integers(0, 3 * 10**24), st.integers(10**24, 5 * 10**24)))
    def pressure_moves(self, net):
        self.np.set(self.plt, net, H)

    @rule(size=st.one_of(st.just(0), st.integers(0, 10**25), st.integers(ASSETS // 2, 2 * ASSETS)))
    def scrvusd_size_moves(self, size):
        self.vault.set(size)                    # (a withdrawal leaves the locked rewards in the vault)
        self.sizes.append(self.vault.totalAssets())
        if (size < ASSETS // 1000 or self.vault.totalAssets() < ASSETS // 1000) and self.r8:
            self.r8 = False                     # (nearly) every holder out: the share price of an empty vault says nothing
            STATS["runs_with_dust"] += 1

    @rule(amount=st.one_of(st.integers(0, 10), st.integers(ASSETS // 10**5, ASSETS // 100), st.integers(ASSETS // 2000, ASSETS // 500)))
    def rewards_are_added_to_scrvusd(self, amount):
        self.vault.reward(amount)
        self._added()

    @rule()
    def anyone_processes_rewards(self):
        if not self.handler.broken():
            self.handler.process_rewards()      # whatever waits on the RewardsHandler goes in (maybe nothing)
            self._added()

    @rule(amount=st.integers(0, 10**23))
    def reserve_is_topped_up(self, amount):
        self.crvusd._mint_for_testing(self.ctl.address, amount)

    @rule(down=RARELY)
    def oracle_breaks_or_recovers(self, down):
        self.np.set_broken(down)
        self.oracle_down = down

    @rule(down=RARELY)
    def rewards_handler_breaks_or_recovers(self, down):
        self.handler.set_broken(down)

    @rule(i=st.integers(0, 1), down=RARELY)
    def pool_breaks_or_recovers(self, i, down):
        self.m[i]["pool"].set_broken(down)

    @rule(wired=st.sampled_from([True, True, True, False]))
    def dao_rewires_the_fees(self, wired):
        self.factory.set_fee_receiver(self.fs.address if wired else self.elsewhere.address)
        self.wired = wired

    @rule(fraction=st.sampled_from([0, FRACTION, PRECISION // 2, PRECISION]))
    def dao_sets_the_slice(self, fraction):
        with boa.env.prank(self.admin):
            self.ctl.set_split_fraction(fraction)

    @rule(seconds=st.sampled_from([0, 600, 86400, 7 * 86400, 7 * 86400, 10**7]))
    def dao_sets_the_pay_limit(self, seconds):
        with boa.env.prank(self.admin):
            self.ctl.set_max_pay_time(seconds)

    @rule(seconds=st.sampled_from([60, 86400, 7 * 86400]))
    def dao_sets_the_averaging_time(self, seconds):
        ema0 = self.ctl.tvl_ema()
        with boa.env.prank(self.admin):
            self.ctl.set_ema_time(seconds)      # settles the average first: a reading
        self._read(ema0)

    @rule(gas=st.sampled_from([0, 3_000_000, 3_000_000, 3_000_000, 10_000_000]))
    def dao_sets_the_step_gas(self, gas):
        with boa.env.prank(self.admin):
            self.ctl.set_step_gas(gas)

    @rule(gains=st.sampled_from([YB_GAINS, YB_GAINS, STEEP, STEEP, ZERO_GAINS]))
    def dao_sets_the_gains(self, gains):
        with boa.env.prank(self.admin):
            self.ctl.set_gains(*gains)
        self.gains = gains

    @rule(i=st.integers(0, 1), percent=st.sampled_from([0, 30, 100]))
    def dao_sweeps_fee_shares(self, i, percent):
        lt = self.lts[i]
        amount = lt.balanceOf(self.ctl.address) * percent // 100
        with boa.env.prank(self.admin):
            self.ctl.recover(lt.address, amount, self.admin)
        self.waiting[i] = min(self.waiting[i], lt.balanceOf(self.ctl.address))
        assert self.ctl.kept(lt.address) == self.waiting[i], f"R3 after a sweep: kept {self.ctl.kept(lt.address)}, waiting {self.waiting[i]}"

    @rule(size=st.integers(0, 3 * ASSETS))
    def dao_posts_the_size(self, size):
        with boa.env.prank(self.admin):
            self.ctl.set_staked_ema(size)       # the readings restart here
        self._read()
        self.sizes.append(size)
        assert self.ctl.integral() == 0 and self.ctl.tvl_ema() == size

    # --- what must always hold -----------------------------------------------

    @invariant()
    def kept_is_never_more_than_held(self):          # R3
        for lt in self.lts:
            assert self.ctl.kept(lt.address) <= lt.balanceOf(self.ctl.address)

    @invariant()
    def crvusd_went_nowhere_else(self):              # R4
        for who in (self.admin, self.outsider, self.fd.address, self.fs.address, self.pid.address):
            assert self.crvusd.balanceOf(who) == 0

    @invariant()
    def no_rate_while_not_active(self):              # R6
        if not self.ctl.active():
            assert self.ctl.rate() == 0

    @invariant()
    def average_is_never_below_what_was_there(self):  # R8
        if self.r8:
            STATS["r8_checks"] += 1
            assert self.ctl.tvl_ema() >= min(self.sizes) * (10**6 - 2) // 10**6, \
                f"R8: average {self.ctl.tvl_ema()} below the smallest size {min(self.sizes)}"


def test_stateful_controller(kit, accts):
    Controller.KIT, Controller.ACCTS = kit, accts
    import os
    from hypothesis import Phase
    phases = [Phase.reuse, Phase.generate] if os.environ.get("NO_SHRINK") else list(Phase)
    run_state_machine_as_test(Controller, settings=settings(
        max_examples=int(os.environ.get("EXAMPLES", "150")), stateful_step_count=40, deadline=None, phases=phases,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much, HealthCheck.data_too_large]))
    print("\nSTATEFUL", STATS)
    # the run must actually have exercised the paths the rules are about
    n = STATS["calls"]                           # the run must have exercised what the rules are about; kept loose,
    assert n > 300 and STATS["steps_ran"] > n // 2 and STATS["steps_failed"] > 0 and STATS["direct_refused"] > 0   # since a random run varies
    assert STATS["payments"] > n // 50 and STATS["conversions"] > n // 200 and STATS["rate_positive"] > n // 10
    assert STATS["lockers_got_shares"] > n // 50 and STATS["unwired_calls"] > 0
    assert STATS["readings"] > n // 10 and STATS["r8_checks"] > n and STATS["runs_with_the_gap"] < STATS["runs"]
    assert STATS["rewired_steps"] > 0
