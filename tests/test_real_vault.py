"""
The controller against the REAL scrvUSD vault code.

scrvUSD is an EIP-1167 proxy to Yearn's VaultV3 3.0.4. Both runtime bytecodes were read from
mainnet (tests/real_vault/) and are placed into the test chain as they are; the proxy is then
initialised the way scrvUSD is (crvUSD as asset, rewards released over 7 days, no accountant,
no strategies, a RewardsHandler holding the reporting role). So every deposit, withdrawal and
reward below runs through the code that runs on chain. Not real here: crvUSD (a mock token)
and the RewardsHandler (a mock that does what the real one does with the vault: transfer,
then process_report(vault)).

The first test compares the vault mock used by all other test files with this real code.
"""
import json
from pathlib import Path

import boa
import pytest

from test_scrvusd_controller import kit, fresh_tx, PRECISION, FRACTION, YB_GAINS   # noqa: F401


HERE = Path(__file__).resolve().parent / "real_vault"
CHAIN = json.loads((HERE / "vault_chain.json").read_text())
IMPL = "0x" + CHAIN["impl"][2:]
WEEK = 7 * 86400
D = 20_000_000 * 10**18          # deposits, about scrvUSD's size
HALF = D // 2                    # sum of half-TVL -> a sink of 2.0
NEAR = 21 * D // 20              # net pressure just above the sink
WEEKLY = 25_000 * 10**18         # a week of scrvUSD rewards (6.5 % a year)
REPORTING_MANAGER, DEPOSIT_LIMIT_MANAGER, PROFIT_UNLOCK_MANAGER = 32, 256, 2048


def _fn(name, inputs=(), outputs=(), view=False):
    return dict(type="function", name=name, stateMutability="view" if view else "nonpayable",
                inputs=[dict(name=f"a{i}", type=t) for i, t in enumerate(inputs)],
                outputs=[dict(name="", type=t) for t in outputs])


VAULT_ABI = json.dumps(
    [_fn("initialize", ("address", "string", "string", "address", "uint256")),
     _fn("set_role", ("address", "uint256")), _fn("set_deposit_limit", ("uint256",)),
     _fn("setProfitMaxUnlockTime", ("uint256",)),
     _fn("deposit", ("uint256", "address"), ("uint256",)),
     _fn("withdraw", ("uint256", "address", "address"), ("uint256",)),
     _fn("redeem", ("uint256", "address", "address"), ("uint256",)),
     _fn("process_report", ("address",), ("uint256", "uint256")),
     _fn("balanceOf", ("address",), ("uint256",), view=True), _fn("apiVersion", (), ("string",), view=True)]
    + [_fn(n, (), ("uint256",), view=True) for n in (
        "pricePerShare", "totalAssets", "totalSupply", "profitUnlockingRate", "lastProfitUpdate",
        "fullProfitUnlockDate", "unlockedShares", "profitMaxUnlockTime")])


class Real:
    """scrvUSD as on chain (real vault code), D deposited by one holder, and the controller on it."""

    def __init__(self, kit, accts, gains=YB_GAINS):
        self.admin, self.holder, self.other = accts[0], accts[2], accts[3]
        self.crvusd = kit["token"].deploy("crvUSD", "crvUSD", 18)
        boa.env.set_code(IMPL, bytes.fromhex((HERE / "VaultV3.runtime.hex").read_text().strip()[2:]))
        proxy = boa.env.generate_address()
        boa.env.set_code(proxy, bytes.fromhex(CHAIN["proxy_code"][2:]))
        self.vault = boa.loads_abi(VAULT_ABI, name="VaultV3").at(proxy)
        self.vault.initialize(self.crvusd.address, "Savings crvUSD", "scrvUSD", self.admin, WEEK)
        self.handler = kit["handler"].deploy(self.crvusd.address, proxy)
        with boa.env.prank(self.admin):
            self.vault.set_role(self.admin, DEPOSIT_LIMIT_MANAGER | PROFIT_UNLOCK_MANAGER)
            self.vault.set_deposit_limit(2**256 - 1)
            self.vault.set_role(self.handler.address, REPORTING_MANAGER)
        for who in (self.holder, self.other):
            with boa.env.prank(who):
                self.crvusd.approve(proxy, 2**256 - 1)
        self.deposit(D)
        # the controller, wired in
        self.np = kit["np"].deploy(0, 0)
        self.mr = kit["mr"].deploy(35 * 10**15)
        fd = kit["fd"].deploy()
        factory = kit["factory"].deploy(kit["agg"].deploy().address)
        self.ctl = kit["ctl"].deploy(self.crvusd.address, factory.address, self.np.address, self.mr.address,
                                     fd.address, proxy, self.handler.address, FRACTION, self.admin)
        factory.set_fee_receiver(kit["splitter"].deploy(self.ctl.address).address)
        with boa.env.prank(self.admin):
            self.ctl.set_pressure_lts([boa.env.generate_address()])
            self.ctl.set_gains(*gains)

    def deposit(self, amount, who=None):
        who = who or self.holder
        self.crvusd._mint_for_testing(who, amount)
        with boa.env.prank(who):
            return self.vault.deposit(amount, who)

    def withdraw(self, amount, who=None):
        who = who or self.holder
        with boa.env.prank(who):
            return self.vault.withdraw(amount, who, who)

    def redeem_all(self, who):
        with boa.env.prank(who):
            return self.vault.redeem(self.vault.balanceOf(who), who, who)

    def reward(self, amount):
        """A reward the way it reaches scrvUSD: crvUSD on the RewardsHandler, then process_rewards() by anyone."""
        self.crvusd._mint_for_testing(self.handler.address, amount)
        with boa.env.prank(self.other):
            self.handler.process_rewards()

    def releasing(self, net=NEAR, reserve=0):
        """scrvUSD is releasing a week of rewards; the controller has taken its first reading."""
        self.reward(WEEKLY)
        self.crvusd._mint_for_testing(self.ctl.address, reserve)
        self.np.set(net, HALF)
        self.trigger()
        return self

    def trigger(self):
        fresh_tx()
        self.ctl.trigger()

    def last_reading_only(self):
        with boa.env.prank(self.admin):
            self.ctl.set_ema_time(1)

    def state(self):
        return self.ctl.rate(), self.ctl.integral(), self.ctl.tvl_ema()


@pytest.fixture
def real(kit, accts):
    return Real(kit, accts)


def _close(a, b, rel=10**9):
    return abs(a - b) * rel <= max(a, b)


def wait(seconds):
    boa.env.time_travel(seconds=seconds)


# --- the real vault, and the mock measured against it ---------------------------

def test_this_is_the_vault_code_on_chain(real):
    assert real.vault.apiVersion() == "3.0.4"
    assert real.vault.profitMaxUnlockTime() == int(CHAIN["profitMaxUnlockTime()"], 16) == WEEK
    assert boa.env.get_code(real.vault.address).hex() == CHAIN["proxy_code"][2:]
    assert len(boa.env.get_code(IMPL)) == 23754


def test_mock_vault_behaves_like_the_real_one(kit, real):
    """The same deposits, withdrawals, rewards and waiting on the real vault code and on the
    mock the other test files use: share price, release rate, release end, time of the last
    addition, deposits and share supply agree at every step, to the wei."""
    mock = kit["vault"].deploy(D)
    views = ("pricePerShare", "profitUnlockingRate", "fullProfitUnlockDate", "lastProfitUpdate", "totalAssets", "totalSupply")
    script = [("reward", WEEKLY), ("wait", 3600), ("size", D * 3 // 2 + 12345), ("wait", 86400), ("reward", WEEKLY // 7 + 1),
              ("wait", 2 * 86400), ("size", D // 3 + 7), ("wait", 5 * 3600 + 13), ("reward", 3 * WEEKLY), ("wait", 6 * 86400),
              ("reward", 10**18 + 1), ("wait", 12), ("size", 2 * D + 1), ("wait", 8 * 86400), ("size", D), ("wait", 3600),
              ("reward", 2), ("wait", 60), ("reward", WEEKLY), ("wait", 4 * 86400), ("reward", 999), ("wait", 86400),
              ("size", D // 1000), ("wait", 3 * 86400 + 1), ("reward", WEEKLY // 3), ("wait", 7 * 86400), ("size", 5 * D)]
    for i, (what, x) in enumerate(script):
        if what == "wait":
            wait(x)
        elif what == "reward":
            real.reward(x)
            mock.reward(x)
        else:
            now = real.vault.totalAssets()
            real.deposit(x - now) if x > now else real.withdraw(now - x)
            mock.set(x)
        for v in views:
            assert getattr(real.vault, v)() == getattr(mock, v)(), f"step {i} {what}: {v}"
    assert real.vault.pricePerShare() > 10**18 + 10**15


# --- the reading on the real vault ----------------------------------------------

@pytest.mark.parametrize("dt", [12, 3600, 86400, 3 * 86400])
def test_reading_is_the_size_of_the_real_vault(real, dt):
    real.releasing().last_reading_only()
    for _ in range(3):
        wait(dt)
        real.trigger()
        assert _close(real.ctl.tvl_ema(), real.vault.totalAssets(), 10**7 if dt == 12 else 10**9)


def test_reading_is_time_weighted_on_the_real_vault(real):
    """A second holder is in with the same amount for the second half of an hour."""
    real.releasing().last_reading_only()
    a = real.vault.totalAssets()
    wait(1800)
    real.deposit(a, real.other)
    wait(1800)
    real.trigger()
    assert _close(real.ctl.tvl_ema(), 4 * a // 3, 10**9)       # harmonic mean of a and 2a


def test_flash_deposit_into_the_real_vault_changes_nothing(real):
    """10x the vault deposited before a trigger and redeemed right after it, in the same block:
    that step, and a day later the next one, are exactly those of the untouched run."""
    real.releasing(reserve=10**24)
    wait(3600)
    with boa.env.anchor():
        real.trigger()
        honest = real.state()
        wait(86400)
        real.trigger()
        honest_next = real.state()
    assert honest[0] > 0 and honest[1] > 0
    real.deposit(10 * D, real.other)
    real.trigger()
    real.redeem_all(real.other)
    assert real.state() == honest
    wait(86400)
    real.trigger()
    assert real.state() == honest_next


def test_stepping_out_of_the_real_vault_for_a_trigger_does_not_pay(real):
    """The holder of half the vault is out for one trigger and back in the same block, and
    nobody triggers for a day: the stream set at that step is half the honest one and the gap
    did not move. A day later less has been paid than in the untouched run, and average and
    stream are those of that run to 0.1 % (the vault is smaller by what was not paid)."""
    real.deposit(D, real.other)                 # `other` holds half of scrvUSD
    with boa.env.prank(real.admin):
        real.ctl.set_staked_ema(2 * D)
    real.releasing(net=2 * NEAR, reserve=10**24)
    wait(3600)
    reserve = real.crvusd.balanceOf(real.ctl.address)
    with boa.env.anchor():
        real.trigger()
        honest = real.state()
        wait(86400)
        real.trigger()
        honest_next, honest_paid = real.state(), reserve - real.crvusd.balanceOf(real.ctl.address)
    out = real.redeem_all(real.other)
    real.trigger()
    real.deposit(out, real.other)
    rate, integral, ema = real.state()
    assert honest[0] * 49 // 100 < rate < honest[0] * 51 // 100
    assert integral == honest[1] and ema == honest[2]
    wait(86400)
    real.trigger()
    paid = reserve - real.crvusd.balanceOf(real.ctl.address)
    assert honest_paid * 49 // 100 < paid < honest_paid * 53 // 100
    for got, want in zip(real.state(), honest_next):
        assert _close(got, want, 10**3)


def test_real_growth_of_the_real_vault_is_followed(real):
    """Deposits really double and stay: 63 % of the way after one week (the ema_time), there after ten."""
    real.releasing(net=0)
    start = real.ctl.tvl_ema()
    real.deposit(real.vault.totalAssets(), real.other)
    doubled = real.vault.totalAssets()
    for week in range(10):
        wait(WEEK)
        real.trigger()
        if week == 0:
            assert _close(real.ctl.tvl_ema(), int(doubled - (doubled - start) * 0.36787944), 10**6)
        real.reward(WEEKLY)
    assert _close(real.ctl.tvl_ema(), real.vault.totalAssets(), 500)   # behind only by the rewards of the last weeks


def test_own_payments_into_the_real_vault(real):
    """The controller pays into the real vault through the RewardsHandler every hour. Each
    payment changes the vault's release; that is noted in the same call, and the next reading
    is the vault's size (as it was before that step's payment) to 1 part in 10^9."""
    real.releasing(net=3 * D, reserve=10**24)
    real.last_reading_only()
    paid = 0
    for _ in range(6):
        wait(3600)
        size, rate_before, bal = real.vault.totalAssets(), real.vault.profitUnlockingRate(), real.crvusd.balanceOf(real.ctl.address)
        real.trigger()
        paid += bal - real.crvusd.balanceOf(real.ctl.address)
        assert real.vault.totalAssets() == size + bal - real.crvusd.balanceOf(real.ctl.address) > size
        assert real.vault.profitUnlockingRate() != rate_before
        assert real.ctl.unlock_rate_last() == real.vault.profitUnlockingRate()
        assert real.ctl.unlock_end_last() == real.vault.fullProfitUnlockDate()
        assert _close(real.ctl.tvl_ema(), size)
    assert paid > 10**21


def test_reward_added_to_the_real_vault_between_two_readings(real):
    """One addition between two readings: read exactly, whether it speeds the release up
    (here the usual case, a week of rewards on top of a running week: x1.8) or slows it
    down. (Before the ceiling on what was released before the last addition, the first case
    read the vault at 128.6 % of its size.)"""
    real.releasing().last_reading_only()
    wait(3 * 86400)
    real.trigger()
    r0, size0 = real.vault.profitUnlockingRate(), real.vault.totalAssets()
    wait(43200)
    real.reward(WEEKLY)
    r1, size1 = real.vault.profitUnlockingRate(), real.vault.totalAssets()
    wait(43200)
    real.trigger()
    exact = (r0 + r1) * size0 * size1 // (r0 * size1 + r1 * size0)
    assert r1 > r0 * 17 // 10 and exact <= real.ctl.tvl_ema() and _close(real.ctl.tvl_ema(), exact, 10**5)
    print("\nREAL top-up halfway through a day: release x%.2f, vault read at %.5f %% of its size in that reading"
          % (r1 / r0, 100 * real.ctl.tvl_ema() / exact))
    # ... and a small one late in the (still running) release, which slows it
    wait(4 * 86400)
    real.trigger()
    r0, size0 = real.vault.profitUnlockingRate(), real.vault.totalAssets()
    wait(43200)
    real.reward(WEEKLY // 20)
    r1, size1 = real.vault.profitUnlockingRate(), real.vault.totalAssets()
    wait(43200)
    real.trigger()
    assert r1 < r0 and _close(real.ctl.tvl_ema(), (r0 + r1) * size0 * size1 // (r0 * size1 + r1 * size0), 10**6)


def _locked(real):
    return real.vault.balanceOf(real.vault.address) * real.vault.pricePerShare() // 10**18


@pytest.mark.parametrize("dust,blocks_later", [(10, 0), (1, 0), (1, 1), (10, 1)])
def test_hidden_release_in_the_real_vault_is_not_read(real, dust, blocks_later):
    """The two widest gaps found while testing, closed (see the tests of the same kind on the
    mock): the release known from the last reading is about to run out; an addition hitches
    onto its last hours, runs and ends within a day without a trigger; a dust addition hides
    it (10 wei), or makes the vault forget its release altogether (1 wei: locks no share).
    That stretch is not read: the average stays where it was."""
    real.releasing().last_reading_only()
    wait(WEEK - 4320)
    real.trigger()
    ema = real.ctl.tvl_ema()
    wait(12 * blocks_later)
    real.reward(_locked(real) * 158 // 1000)
    wait(86400)
    real.reward(dust)
    assert (real.vault.fullProfitUnlockDate() == 0) == (dust == 1)
    real.trigger()
    assert real.ctl.tvl_ema() == ema


def test_two_additions_to_the_real_vault_between_two_readings(real):
    """The known gap that is left, on the real vault, at the worst case a random search found
    for a day between two readings: 3.7 days of the release left, 8 % of what is locked added
    right after the first reading (the release gets faster), 21 % right before the second
    (it gets slower again). Read 1.4 % too small in that one reading."""
    real.releasing().last_reading_only()
    wait(WEEK - int(3.703 * 86400))
    real.trigger()
    r0 = real.vault.profitUnlockingRate()
    first = _locked(real) * 827 // 10000
    real.reward(first)
    r1 = real.vault.profitUnlockingRate()
    wait(86400)
    second = _locked(real) * 208 // 1000
    real.reward(second)
    assert r1 > r0 and real.vault.profitUnlockingRate() < r1
    real.trigger()
    read = real.ctl.tvl_ema() * 10000 // real.vault.totalAssets()
    print("\nREAL two additions a day apart: vault read at %.2f %% in that reading; crvUSD added (it goes to all holders): %.0f + %.0f"
          % (read / 100, first / 1e18, second / 1e18))
    assert 9800 <= read <= 9950


def test_rounding_cannot_move_the_share_price_of_the_real_vault(real):
    """300 deposits and withdrawals of awkward amounts within an hour (each one rounds in the
    vault's favour): the share price moves by less than a reading can see."""
    real.releasing().last_reading_only()
    with boa.env.anchor():
        wait(3600)
        real.trigger()
        honest, pps_honest = real.ctl.tvl_ema(), real.vault.pricePerShare()
    for i in range(300):
        real.deposit(10**18 + 7 * i + 1, real.other)
        with boa.env.prank(real.other):
            real.vault.redeem(real.vault.balanceOf(real.other), real.other, real.other)
    wait(3600)
    real.trigger()
    assert real.vault.pricePerShare() - pps_honest <= 1
    assert _close(real.ctl.tvl_ema(), honest)


def test_dry_spell_on_the_real_vault(real):
    """No rewards for more than a week: the release ends, the share price stands still and
    the average holds whatever happens to the deposits - until a payment or a reward starts a
    release again."""
    real.releasing().last_reading_only()
    wait(8 * 86400)
    real.trigger()
    ema = real.ctl.tvl_ema()
    assert _close(ema, real.vault.totalAssets())
    real.deposit(D, real.other)
    wait(3 * 86400)
    real.trigger()
    assert real.ctl.tvl_ema() == ema            # blind: nothing is being released
    real.reward(WEEKLY)
    real.trigger()
    wait(3600)
    real.trigger()
    assert _close(real.ctl.tvl_ema(), real.vault.totalAssets())


def test_reward_after_a_dry_spell_is_read_from_the_addition_on(real):
    """Closed (found 4 Dec 2026): scrvUSD has released nothing for a while (no reward for
    more than a week), then a reward is added between two triggers, here an hour before the
    second of two a day apart. The new release used to be counted for the whole day: the
    vault read 24.0x too large. Now it is counted from the addition on."""
    real.releasing().last_reading_only()
    wait(8 * 86400)
    real.trigger()
    wait(23 * 3600)
    real.deposit(D, real.other)
    real.reward(WEEKLY)
    wait(3600)
    real.trigger()
    print("\nREAL reward after a dry spell, an hour before the trigger of the day: vault read at %.7f x its size"
          % (real.ctl.tvl_ema() / real.vault.totalAssets()))
    assert _close(real.ctl.tvl_ema(), real.vault.totalAssets())


@pytest.mark.parametrize("gap_days,low,high", [(1, 1070, 1090), (3, 1300, 1380)])
def test_dust_and_two_rewards_after_a_dry_spell_on_the_real_vault(real, gap_days, low, high):
    """After a dry spell: (a) dust right after the reading and a reward an hour before the
    next one: read 0.03 - 0.05 % too large. (The dust release itself counts for nothing, but
    the vault rounds the merged release's time to whole seconds, so it looks up to a second
    older than it is: about one second of release too much, here against the 3,600 since the
    reward.) (b) what
    is left, pinned: two additions half an hour apart shortly before the next reading - what
    the first released before the second is counted too high, by up to unlock time / (unlock
    time - time since the reading): the vault reads 1.08x after a day, 1.34x after three."""
    real.releasing().last_reading_only()
    wait(8 * 86400)
    real.trigger()
    with boa.env.anchor():
        wait(12)
        real.reward(10**15)
        wait(gap_days * 86400 - 3600)
        real.reward(WEEKLY)
        assert real.vault.fullProfitUnlockDate() - real.vault.lastProfitUpdate() < WEEK     # merged into the dust release
        wait(3600)
        real.trigger()
        assert real.vault.totalAssets() <= real.ctl.tvl_ema() and _close(real.ctl.tvl_ema(), real.vault.totalAssets(), 1500)
    wait(gap_days * 86400 - 3600)
    real.reward(WEEKLY)
    wait(1800)
    real.reward(10**15)
    wait(1800)
    real.trigger()
    assert low <= real.ctl.tvl_ema() * 1000 // real.vault.totalAssets() <= high


def test_hidden_speed_up_then_dust_on_the_real_vault(real):
    """A week of rewards right after a reading (release x1.8), dust ten minutes before the
    next one a day later. Not read too small (the old release counted up to the dust
    addition would give 1/1.8), and not too large either."""
    real.releasing().last_reading_only()
    wait(3 * 86400)
    real.trigger()
    r0 = real.vault.profitUnlockingRate()
    real.reward(WEEKLY)
    assert real.vault.profitUnlockingRate() > r0 * 17 // 10
    wait(86400 - 600)
    real.reward(10**15)
    wait(600)
    real.trigger()
    assert real.vault.totalAssets() <= real.ctl.tvl_ema() and _close(real.ctl.tvl_ema(), real.vault.totalAssets(), 10**4)


@pytest.mark.parametrize("dry", [False, True])
def test_unlock_time_changed_on_the_real_vault_is_not_read(real, dry):
    """The Curve DAO shortens scrvUSD's unlock time (7 -> 3 days) and a reward is added, all
    between two readings: the vault's releases no longer fit its unlock time, so what was
    released cannot be told. Not read (and no revert); the next stretch is read again."""
    real.releasing().last_reading_only()
    wait(8 * 86400 if dry else 86400)
    real.trigger()
    ema = real.ctl.tvl_ema()
    wait(3600)
    if dry:
        real.reward(WEEKLY)                     # a fresh release over 7 days ...
    with boa.env.prank(real.admin):
        real.vault.setProfitMaxUnlockTime(3 * 86400)        # ... longer than the unlock time is now
    if not dry:
        real.reward(WEEKLY)                     # the running release had 6 days left: more than the unlock time now
    wait(3600)
    real.deposit(D, real.other)
    real.trigger()
    assert real.ctl.tvl_ema() == ema
    wait(3600)
    real.trigger()                              # nothing added since the last reading: read as usual
    assert _close(real.ctl.tvl_ema(), real.vault.totalAssets())


def test_unlock_time_shortened_below_a_running_release_does_not_block(real):
    """The DAO shortens the unlock time to 5 days while a release with 6 days left is running;
    two days later (4 days left, so the vault merges it without trouble) a reward is added.
    The release known from the last reading does not fit the unlock time: that stretch is not
    read, and - the point of this test - the step does not revert, now or later."""
    real.releasing().last_reading_only()
    wait(86400)
    real.trigger()
    ema = real.ctl.tvl_ema()
    with boa.env.prank(real.admin):
        real.vault.setProfitMaxUnlockTime(5 * 86400)
    wait(2 * 86400)
    real.reward(WEEKLY)
    assert real.vault.fullProfitUnlockDate() - real.vault.lastProfitUpdate() <= 5 * 86400
    wait(3600)
    real.deposit(D, real.other)
    real.trigger()
    assert real.ctl.tvl_ema() == ema
    wait(3600)
    real.trigger()
    assert _close(real.ctl.tvl_ema(), real.vault.totalAssets())


@pytest.mark.parametrize("reward_in_between", [False, True])
def test_release_switched_off_on_the_real_vault(real, reward_in_between):
    """The Curve DAO (the vault's role manager) switches the release off: everything still
    locked is released at once and the share price jumps. Not something an outsider can do."""
    real.releasing().last_reading_only()
    wait(86400)
    real.trigger()
    ema, size = real.ctl.tvl_ema(), real.vault.totalAssets()
    wait(3600)
    if reward_in_between:
        real.reward(WEEKLY // 10)
        size = real.vault.totalAssets()
        wait(3600)
    pps = real.vault.pricePerShare()
    with boa.env.prank(real.admin):
        real.vault.setProfitMaxUnlockTime(0)
    assert real.vault.pricePerShare() > pps + pps // 10**4
    real.trigger()
    assert real.ctl.tvl_ema() == ema            # not read (with a reward in between this read the vault at 0.6 % of its size)
    real.reward(WEEKLY)                         # the DAO switches the release on again; rewards come in
    with boa.env.prank(real.admin):
        real.vault.setProfitMaxUnlockTime(WEEK)
    real.trigger()
    real.reward(WEEKLY)
    real.trigger()
    wait(3600)
    real.trigger()
    assert _close(real.ctl.tvl_ema(), real.vault.totalAssets())
